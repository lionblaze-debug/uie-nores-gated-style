"""D5: style-head ensemble + PSNR-aligned finetune + richer reliability gate.

Reuses the full-image NORES cache (d3_cache_nores.pt) and saved heads, no new
backbone forwards.  Three low-cost upgrades over D3-v2/D4:

  A. Ensemble: average the raw residual-affine parameters of several style
     heads (seed42 mlp/gate-style, seed123 mlp/gate-style, wide, pca).
  B. PSNR-aligned finetune: initialise from the seed42 mlp head and continue
     training with pixel MSE on full images (crops), early-stopped on holdout.
  C. Reliability gate v2: RelGate input is augmented with cheap per-image
     statistics computed from y0 only (brightness/saturation/contrast/colour
     cast/gradient/dark-channel) and head-disagreement statistics.  OOF
     Delta-PSNR labels are loaded from d4_nores.npz (or recomputed).

All variants use the 3-class domain classifier p(non-EUVP) and the
reliability gate, evaluated on holdout and the full-image test split.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parents[1] / "data" / "video131", HERE.parents[1] / "scripts"):
    if str(_p) not in sys.path and Path(_p).exists():
        sys.path.insert(0, str(_p))

from probe_affine_ceiling import psnr_per_image  # noqa: E402
from probe_gated_style import GatedStyleHead, apply_style, stratified_boot  # noqa: E402
from probe_gated_style_full import batch_crops, summarize  # noqa: E402
from probe_style_extra import LowRankStyleHead, RelGate  # noqa: E402
from probe_gated_style_full2 import DomainClf  # noqa: E402
from train_rgb_v7 import gradient_loss  # noqa: E402


def style_only_head(sd, d_in, hid=256, device="cpu"):
    h = GatedStyleHead(d_in, hid=hid, use_gate=False)
    sd2 = {k: v for k, v in sd.items() if k.startswith("style.")}
    h.load_state_dict(sd2)
    return h.to(device).eval()


def raw_matrix(head, Z, device, bs=2048):
    outs = []
    with torch.inference_mode():
        for s in range(0, len(Z), bs):
            raw, _ = head(Z[s:s + bs].to(device))
            outs.append(raw.float().cpu().numpy())
    return np.concatenate(outs, 0).astype(np.float32)


def y0_stats_one(y):
    """Cheap per-image statistics from a y0 tensor [3,H,W] (half/cpu ok)."""
    x = y.float()
    H, W = x.shape[1], x.shape[2]
    st = max(1, int(math.ceil(max(H, W) / 320)))
    xs = x[:, ::st, ::st].contiguous()
    r, g, b = xs[0], xs[1], xs[2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    mx = xs.max(0).values
    mn = xs.min(0).values
    sat = (mx - mn) / (mx + 1e-5)
    gx = (lum[:, 1:] - lum[:, :-1]).abs().mean() if W > 1 else lum.new_zeros(())
    gy = (lum[1:, :] - lum[:-1, :]).abs().mean() if H > 1 else lum.new_zeros(())
    lf = lum.flatten()
    ql = torch.quantile(lf, torch.tensor([0.1, 0.5, 0.9], dtype=lum.dtype))
    sf = sat.flatten()
    qs = torch.quantile(sf, torch.tensor([0.9], dtype=lum.dtype))[0]
    dark = torch.quantile(mn.flatten(), torch.tensor([0.1], dtype=lum.dtype))[0]
    f = torch.stack([
        r.mean(), g.mean(), b.mean(), r.std(), g.std(), b.std(),
        lum.mean(), lum.std(), ql[0], ql[1], ql[2],
        sat.mean(), sat.std(), qs,
        (r - g).mean(), ((r + g) * 0.5 - b).mean(),
        0.5 * (gx + gy), dark,
        (xs > 0.95).float().mean(), (xs < 0.05).float().mean(),
    ])
    return f.numpy().astype(np.float32)


def stats_matrix(Y0, tag=""):
    out = []
    t0 = time.time()
    for i, y in enumerate(Y0):
        out.append(y0_stats_one(y))
        if (i + 1) % 800 == 0 or i + 1 == len(Y0):
            print(f"  [stats {tag}] {i+1}/{len(Y0)} ({time.time()-t0:.0f}s)", flush=True)
    return np.stack(out, 0)


def dis_features(raw_list):
    """raw_list: list of [N,12] float arrays -> [N,5] disagreement features."""
    arr = np.stack(raw_list, 0)                     # [H,N,12]
    std_norm = np.linalg.norm(arr.std(0), axis=1)
    base = arr[0]
    d_pair = np.stack([np.linalg.norm(base - arr[k], axis=1)
                       for k in range(1, len(raw_list))], 1)   # [N,H-1]
    mag = np.linalg.norm(arr, axis=2).mean(0)
    return np.concatenate([std_norm[:, None], d_pair, mag[:, None]], 1).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--heads42", type=Path, required=True)
    ap.add_argument("--heads123", type=Path, required=True)
    ap.add_argument("--heads_extra", type=Path, required=True)
    ap.add_argument("--oof_npz", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--npz", type=Path, default=None)
    ap.add_argument("--save_heads", type=Path, default=None)
    ap.add_argument("--tag", default="nores")
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--holdout_frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    # finetune
    ap.add_argument("--ft_epochs", type=int, default=8)
    ap.add_argument("--ft_lr", type=float, default=2e-4)
    ap.add_argument("--ft_batch", type=int, default=8)
    ap.add_argument("--ft_grad", type=float, default=0.0,
                    help="optional gradient-loss weight during MSE finetune")
    # reliability gate v2
    ap.add_argument("--rel_epochs", type=int, default=40)
    ap.add_argument("--rel_lr", type=float, default=1e-3)
    ap.add_argument("--rel_hid", type=int, default=256)
    # OOF fallback
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--oof_epochs", type=int, default=18)
    ap.add_argument("--force_oof", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    t0 = time.time()

    # ---------------- cache ----------------
    print(f"[d5] loading cache {args.cache}", flush=True)
    c = torch.load(args.cache, map_location="cpu", weights_only=False)
    tr_names = list(c["tr_names"]); tr_groups = np.array(c["tr_groups"])
    te_names = list(c["te_names"]); te_groups = np.array(c["te_groups"])
    tr_X = c["tr_X"].astype(np.float32); te_X = c["te_X"].astype(np.float32)
    tr_y0, tr_gt, tr_p0 = c["tr_y0"], c["tr_gt"], c["tr_p0"].astype(np.float64)
    te_y0, te_gt, te_p0 = c["te_y0"], c["te_gt"], c["te_p0"].astype(np.float64)
    print(f"[d5] cache loaded {time.time()-t0:.0f}s train={len(tr_names)} test={len(te_names)}", flush=True)

    # ---------------- load heads ----------------
    c42 = torch.load(args.heads42, map_location="cpu", weights_only=False)
    c123 = torch.load(args.heads123, map_location="cpu", weights_only=False)
    cex = torch.load(args.heads_extra, map_location="cpu", weights_only=False)
    xm = np.asarray(c42["xm"], dtype=np.float32); xs = np.asarray(c42["xs"], dtype=np.float32)
    for nm, ck in (("123", c123), ("extra", cex)):
        d = float(np.max(np.abs(np.asarray(ck["xm"], dtype=np.float32) - xm)))
        if d > 1e-4:
            print(f"[d5] WARN xm differs for {nm}: {d:.2e}", flush=True)
    d_in = int(tr_X.shape[1])
    Ztr = torch.from_numpy(((tr_X - xm) / xs).astype(np.float32))
    Zte = torch.from_numpy(((te_X - xm) / xs).astype(np.float32))

    heads = {}
    heads["mlp42"] = style_only_head(c42["methods"]["mlp"], d_in, 256, device)
    heads["gate42"] = style_only_head(c42["methods"]["gate"], d_in, 256, device)
    heads["mlp123"] = style_only_head(c123["methods"]["mlp"], d_in, 256, device)
    heads["gate123"] = style_only_head(c123["methods"]["gate"], d_in, 256, device)
    hw = GatedStyleHead(d_in, hid=512, use_gate=False)
    hw.load_state_dict(cex["wide"]); heads["wide"] = hw.to(device).eval()
    hp = LowRankStyleHead(d_in, cex["basis"].float(), hid=256)
    hp.load_state_dict(cex["pca"]); heads["pca"] = hp.to(device).eval()
    print(f"[d5] heads loaded {list(heads)} ({time.time()-t0:.0f}s)", flush=True)

    raws_tr = {k: raw_matrix(h, Ztr, device) for k, h in heads.items()}
    raws_te = {k: raw_matrix(h, Zte, device) for k, h in heads.items()}

    # ---------------- holdout split (identical to D3/D4) ----------------
    rng2 = np.random.default_rng(0)
    hold = np.zeros(len(tr_names), dtype=bool)
    for gname in ("coral", "uieb", "euvp"):
        ids = np.where(tr_groups == gname)[0]
        if len(ids) == 0:
            continue
        rng2.shuffle(ids)
        hold[ids[:max(1, int(args.holdout_frac * len(ids)))]] = True
    fit_idx = np.where(~hold)[0]; hold_idx = np.where(hold)[0]
    fit_groups = tr_groups[fit_idx]

    # ---------------- domain classifier (same as full2) ----------------
    gmap = {"coral": 0, "uieb": 1, "euvp": 2}
    ytr_dom = np.array([gmap[g] for g in tr_groups]); yte_dom = np.array([gmap[g] for g in te_groups])
    clf = DomainClf(d_in).to(device)
    cnt = np.array([max(1, (ytr_dom[fit_idx] == k).sum()) for k in range(3)], dtype=np.float32)
    w_cls = torch.tensor(cnt.sum() / (3.0 * cnt), device=device)
    opt_c = torch.optim.AdamW(clf.parameters(), lr=1e-3, weight_decay=1e-2)
    best_c = (-1e9, None, -1, -1.0)
    dom_epochs = 12 if args.smoke else 60
    for ep in range(dom_epochs):
        clf.train()
        perm = torch.randperm(len(fit_idx))
        for s in range(0, len(perm), 64):
            gi = fit_idx[perm[s:s + 64].numpy()]
            loss = F.cross_entropy(clf(Ztr[gi].to(device)),
                                    torch.tensor(ytr_dom[gi], dtype=torch.long, device=device),
                                    weight=w_cls)
            opt_c.zero_grad(); loss.backward(); opt_c.step()
        if ep % 4 == 3 or ep == dom_epochs - 1:
            clf.eval()
            with torch.no_grad():
                lh = clf(Ztr[hold_idx].to(device))
                ah = lh.argmax(1).cpu().numpy(); yh = ytr_dom[hold_idx]
                bal = float(np.mean([(ah[yh == k] == k).mean()
                                     for k in range(3) if (yh == k).any()]))
                acc = float((ah == yh).mean())
            if bal > best_c[0]:
                best_c = (bal, {k: v.detach().clone() for k, v in clf.state_dict().items()}, ep, acc)
    if best_c[1] is not None:
        clf.load_state_dict(best_c[1])
    clf.eval()
    with torch.no_grad():
        pdom_h = F.softmax(clf(Ztr[hold_idx].to(device)), 1).cpu().numpy()[:, :2].sum(1).astype(np.float32)
        pdom_t = F.softmax(clf(Zte.to(device)), 1).cpu().numpy()[:, :2].sum(1).astype(np.float32)
        pt_full = F.softmax(clf(Zte.to(device)), 1).cpu().numpy()
    print(f"[d5] dom clf holdout bal_acc={best_c[0]:.3f} acc={best_c[3]:.3f} "
          f"test acc={float((pt_full.argmax(1) == yte_dom).mean()):.3f} ({time.time()-t0:.0f}s)", flush=True)

    # ---------------- extra features: stats + disagreement ----------------
    stat_tr = stats_matrix(tr_y0, "train")
    stat_te = stats_matrix(te_y0, "test")
    dis_tr = dis_features([raws_tr[k] for k in ("mlp42", "mlp123", "gate42", "gate123", "wide", "pca")])
    dis_te = dis_features([raws_te[k] for k in ("mlp42", "mlp123", "gate42", "gate123", "wide", "pca")])
    extra_tr = np.concatenate([stat_tr, dis_tr], 1).astype(np.float32)
    extra_te = np.concatenate([stat_te, dis_te], 1).astype(np.float32)
    em = extra_tr[fit_idx].mean(0); es = extra_tr[fit_idx].std(0) + 1e-6
    extra_tr_n = (extra_tr - em) / es; extra_te_n = (extra_te - em) / es
    Ftr = torch.from_numpy(np.concatenate([Ztr.numpy(), extra_tr_n], 1).astype(np.float32))
    Fte = torch.from_numpy(np.concatenate([Zte.numpy(), extra_te_n], 1).astype(np.float32))
    d_new = int(Ftr.shape[1])
    print(f"[d5] gate features: base {d_in} + extra {extra_tr.shape[1]} (stats 20 + dis 5) = {d_new} "
          f"({time.time()-t0:.0f}s)", flush=True)

    # ---------------- OOF labels ----------------
    oof_delta = None
    oof_src = "recomputed"
    if (not args.force_oof) and (not args.smoke) and args.oof_npz is not None:
        try:
            oz = np.load(args.oof_npz, allow_pickle=True)
            cand = oz["oof_delta"].astype(np.float64)
            if len(cand) == len(tr_names):
                oof_delta = cand; oof_src = str(args.oof_npz)
        except Exception as e:  # noqa: BLE001
            print(f"[d5] WARN could not load oof npz: {e}", flush=True)
    if oof_delta is None:
        print("[d5] computing OOF deltas", flush=True)
        rng_f = np.random.default_rng(args.seed + 7)
        fold_id = np.full(len(tr_names), -1, dtype=int)
        folds = 2 if args.smoke else args.folds
        for gname in ("coral", "uieb", "euvp"):
            ids = fit_idx[fit_groups == gname].copy()
            rng_f.shuffle(ids)
            for j, i in enumerate(ids):
                fold_id[i] = j % folds
        oof_delta = np.full(len(tr_names), np.nan, dtype=np.float64)
        oof_ep = 1 if args.smoke else args.oof_epochs
        for k in range(folds):
            val = np.where(fold_id == k)[0]
            trn = np.where((fold_id >= 0) & (fold_id != k))[0]
            if len(val) == 0 or len(trn) == 0:
                continue
            torch.manual_seed(args.seed + 31 * k)
            h = GatedStyleHead(d_in, hid=256, use_gate=False).to(device)
            opt = torch.optim.AdamW(h.parameters(), lr=1e-3, weight_decay=1e-3)
            rngt = np.random.default_rng(args.seed + 31 * k)
            for ep in range(oof_ep):
                h.train()
                perm = rngt.permutation(trn)
                for s in range(0, len(perm), 32):
                    gi = perm[s:s + 32]
                    yb, gb = batch_crops(tr_y0, tr_gt, gi, args.crop, rngt, device)
                    raw, g = h(Ztr[gi].to(device))
                    out = apply_style(yb, raw, g)
                    loss = F.l1_loss(out, gb) + 0.1 * gradient_loss(out, gb)
                    opt.zero_grad(); loss.backward()
                    torch.nn.utils.clip_grad_norm_(h.parameters(), 1.0); opt.step()
            ps, _ = psnr_on_full_wrap(h, Ztr, tr_y0, tr_gt, val, device)
            oof_delta[val] = ps - tr_p0[val]
            print(f"  [oof fold {k}] n_val={len(val)} mean_delta={float(oof_delta[val].mean()):+.3f} "
                  f"({time.time()-t0:.0f}s)", flush=True)

    oof_idx = np.where(~np.isnan(oof_delta))[0]
    y_pos = (oof_delta[oof_idx] > 0.02).astype(np.float32)
    n_pos = max(1.0, float(y_pos.sum())); n_neg = max(1.0, float(len(y_pos) - y_pos.sum()))
    pos_w = torch.tensor(min(5.0, max(0.2, n_neg / n_pos)), device=device)

    # ---------------- reliability gate v2 ----------------
    rel_epochs = 4 if args.smoke else args.rel_epochs
    rel2 = RelGate(d_new, hid=args.rel_hid).to(device)
    opt_r = torch.optim.AdamW(rel2.parameters(), lr=args.rel_lr, weight_decay=1e-2)
    for ep in range(rel_epochs):
        rel2.train()
        perm = np.random.default_rng(args.seed + ep).permutation(len(oof_idx))
        for s in range(0, len(perm), 64):
            gi = oof_idx[perm[s:s + 64]]
            logits = rel2(Ftr[gi].to(device))
            yb = torch.tensor((oof_delta[gi] > 0.02).astype(np.float32), device=device)
            loss = F.binary_cross_entropy_with_logits(logits, yb, pos_weight=pos_w)
            opt_r.zero_grad(); loss.backward(); opt_r.step()
    rel2.eval()
    with torch.no_grad():
        prel2_h = torch.sigmoid(rel2(Ftr[hold_idx].to(device))).cpu().numpy().astype(np.float32)
        prel2_t = torch.sigmoid(rel2(Fte.to(device))).cpu().numpy().astype(np.float32)
    print(f"[d5] rel2: oof_n={len(oof_idx)} pos_rate={float(y_pos.mean()):.3f} "
          f"test mean p={prel2_t.mean():.3f} by group="
          f"{ {g: round(float(prel2_t[te_groups==g].mean()), 3) for g in ('coral','uieb','euvp')} } "
          f"({time.time()-t0:.0f}s)", flush=True)

    # ---------------- PSNR-aligned finetune ----------------
    ft_epochs = 2 if args.smoke else args.ft_epochs
    hmse = GatedStyleHead(d_in, hid=256, use_gate=False).to(device)
    hmse.load_state_dict({k: v for k, v in c42["methods"]["mlp"].items() if k.startswith("style.")})
    ft_best = (-1e9, None, -1)
    if ft_epochs > 0:
        opt_f = torch.optim.AdamW(hmse.parameters(), lr=args.ft_lr, weight_decay=1e-3)
        rngf = np.random.default_rng(args.seed + 777)
        for ep in range(ft_epochs):
            hmse.train()
            perm = rngf.permutation(fit_idx)
            for s in range(0, len(perm), args.ft_batch):
                gi = perm[s:s + args.ft_batch]
                yb, gb = batch_crops(tr_y0, tr_gt, gi, args.crop, rngf, device)
                raw, _ = hmse(Ztr[gi].to(device))
                out = apply_style(yb, raw, None)
                loss = F.mse_loss(out, gb)
                if args.ft_grad > 0:
                    loss = loss + args.ft_grad * gradient_loss(out, gb)
                opt_f.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(hmse.parameters(), 1.0); opt_f.step()
            if ep % 2 == 1 or ep == ft_epochs - 1:
                hp, _ = psnr_on_full_wrap(hmse, Ztr, tr_y0, tr_gt, hold_idx, device)
                hm = float(hp.mean())
                print(f"  [ft ep {ep+1}] holdout full PSNR {hm:.4f} ({time.time()-t0:.0f}s)", flush=True)
                if hm > ft_best[0]:
                    ft_best = (hm, {k: v.detach().clone() for k, v in hmse.state_dict().items()}, ep)
        if ft_best[1] is not None:
            hmse.load_state_dict(ft_best[1])
        hmse.eval()
        print(f"[d5] mse-finetune best holdout {ft_best[0]:.4f} @ep{ft_best[2]+1}", flush=True)
    raws_tr["mlp_mse"] = raw_matrix(hmse, Ztr, device)
    raws_te["mlp_mse"] = raw_matrix(hmse, Zte, device)

    # ---------------- ensembles ----------------
    ens_defs = {
        "ens2": ["mlp42", "mlp123"],
        "ens4": ["mlp42", "mlp123", "wide", "pca"],
        "ens6": ["mlp42", "mlp123", "gate42", "gate123", "wide", "pca"],
        "ensall": ["mlp42", "mlp123", "gate42", "gate123", "wide", "pca", "mlp_mse"],
    }
    for en, members in ens_defs.items():
        raws_tr[en] = np.mean([raws_tr[m] for m in members], 0).astype(np.float32)
        raws_te[en] = np.mean([raws_te[m] for m in members], 0).astype(np.float32)

    # ---------------- evaluation ----------------
    P0_h = tr_p0[hold_idx]; G_h = tr_groups[hold_idx]
    P0_t = te_p0; G_t = te_groups

    def eval_variant(raws_split, g, split):
        if split == "test":
            idxs = np.arange(len(te_names)); Y0 = te_y0; GT = te_gt; P0 = P0_t; grp = G_t
        else:
            idxs = np.arange(len(hold_idx)); Y0 = tr_y0; GT = tr_gt; P0 = P0_h; grp = G_h
            raw_src = raws_split[hold_idx] if len(raws_split) != len(hold_idx) else raws_split
        ps = []
        for j in idxs:
            raw = torch.from_numpy(raws_split[j] if split == "test" else raw_src[j]).unsqueeze(0).to(device)
            y0 = Y0[hold_idx[j]] if split == "holdout" else Y0[j]
            gt = GT[hold_idx[j]] if split == "holdout" else GT[j]
            gv = torch.tensor([float(g[j])], device=device)
            out = apply_style(y0.float().unsqueeze(0).to(device), raw, gv)
            ps.append(float(psnr_per_image(out, gt.float().unsqueeze(0).to(device))[0]))
        ps = np.array(ps, dtype=np.float64)
        res = summarize(P0, ps, grp)
        res["gate_mean"] = {gr: float(g[grp == gr].mean()) for gr in ("coral", "uieb", "euvp")}
        return ps, res

    def log(name, res, split):
        print(f"[d5] {split:7s} {name:26s} pooled {res['pooled']:.4f} "
              f"d={res['vs_base_pooled']['delta']:+.4f} "
              f"CI[{res['vs_base_pooled']['ci95'][0]:+.4f},{res['vs_base_pooled']['ci95'][1]:+.4f}] "
              f"p={res['vs_base_pooled']['p']:.4f} "
              f"{ {g: round(v['delta'], 3) for g, v in res['groups'].items()} }", flush=True)

    # holdout domain/reliability probabilities are aligned to hold_idx order
    assert len(pdom_h) == len(hold_idx) and len(prel2_h) == len(hold_idx)

    # select hard tau on holdout for ens4 using domain*rel2
    tau_table = []
    for tau in (0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.8):
        gh = pdom_h * (prel2_h >= tau).astype(np.float32)
        _, rh = eval_variant(raws_tr["ens4"], gh, "holdout")
        bal = float(np.mean([v["delta"] for v in rh["groups"].values()]))
        tau_table.append((tau, bal, rh["pooled"], rh["vs_base_pooled"]["delta"]))
    best_tau = max(tau_table, key=lambda x: x[1])[0]
    print(f"[d5] rel2 tau on holdout: {best_tau} table="
          f"{[(t, round(b, 3), round(p, 4)) for t, b, p, _ in tau_table]}", flush=True)

    # variant specs: (name, raw_key, gate kind & split args)
    specs = [
        ("mlp42_dom_soft", "mlp42", "dom"),
        ("mlp123_dom_soft", "mlp123", "dom"),
        ("wide_dom_soft", "wide", "dom"),
        ("pca_dom_soft", "pca", "dom"),
        ("mlp_mse_ungated", "mlp_mse", "one"),
        ("mlp_mse_dom_soft", "mlp_mse", "dom"),
        ("ens2_dom_soft", "ens2", "dom"),
        ("ens4_dom_soft", "ens4", "dom"),
        ("ens6_dom_soft", "ens6", "dom"),
        ("ensall_dom_soft", "ensall", "dom"),
        ("mlp42_domrel2_soft", "mlp42", "dom_rel"),
        ("ens4_rel2_soft", "ens4", "rel"),
        ("ens4_domrel2_soft", "ens4", "dom_rel"),
        ("ens4_domrel2_hard", "ens4", "dom_relhard"),
        ("ens6_domrel2_soft", "ens6", "dom_rel"),
        ("ens6_domrel2_hard", "ens6", "dom_relhard"),
        ("ensall_domrel2_soft", "ensall", "dom_rel"),
        ("ensall_domrel2_hard", "ensall", "dom_relhard"),
        ("mlp_mse_domrel2_soft", "mlp_mse", "dom_rel"),
    ]
    if args.smoke:
        specs = specs[:8] + specs[11:14]

    def gate_arr(kind, split):
        if split == "test":
            pd, pr, grp = pdom_t, prel2_t, te_groups
        else:
            pd, pr, grp = pdom_h, prel2_h, tr_groups[hold_idx]
        ones = np.ones_like(pd)
        if kind == "one":
            return ones
        if kind == "dom":
            return pd.copy()
        if kind == "rel":
            return pr.copy()
        if kind == "dom_rel":
            return pd * pr
        if kind == "dom_relhard":
            return pd * (pr >= best_tau).astype(np.float32)
        raise ValueError(kind)

    results = {
        "tag": args.tag, "cache": str(args.cache), "protocol": "full",
        "test": len(te_names), "train": len(tr_names),
        "config": {"ft_epochs": args.ft_epochs, "ft_lr": args.ft_lr, "ft_grad": args.ft_grad,
                   "rel_epochs": args.rel_epochs, "rel_lr": args.rel_lr, "rel_hid": args.rel_hid,
                   "seed": args.seed, "oof_src": oof_src, "rel2_tau": float(best_tau)},
        "baseline": {"psnr": float(te_p0.mean()),
                     "groups": {g: float(te_p0[te_groups == g].mean()) for g in ("coral", "uieb", "euvp")}},
        "domain_clf": {"holdout_bal_acc": float(best_c[0]), "holdout_acc": float(best_c[3]),
                       "test_acc": float((pt_full.argmax(1) == yte_dom).mean()),
                       "test_pdom_by_group": {g: float(pdom_t[te_groups == g].mean())
                                              for g in ("coral", "uieb", "euvp")}},
        "rel2": {"n_oof": int(len(oof_idx)), "pos_rate": float(y_pos.mean()),
                 "holdout_mean_p": float(prel2_h.mean()), "test_mean_p": float(prel2_t.mean()),
                 "test_p_by_group": {g: float(prel2_t[te_groups == g].mean())
                                     for g in ("coral", "uieb", "euvp")}},
        "finetune": {"holdout_best": float(ft_best[0]), "best_ep": int(ft_best[2] + 1),
                     "holdout_psnr_by_ep": []},
        "thresholds": {"rel2_tau_table": [(float(t), float(b), float(p)) for t, b, p, _ in tau_table]},
        "ensembles": ens_defs,
        "variants_holdout": {}, "variants_test": {},
    }
    arrays = {"groups": te_groups, "names": np.array(te_names), "base": te_p0,
              "pdom": pdom_t, "prel2": prel2_t, "oof_delta": oof_delta,
              "hold_groups": G_h, "hold_base": P0_h, "hold_pdom": pdom_h, "hold_prel2": prel2_h}

    for name, key, kind in specs:
        g_t = gate_arr(kind, "test")
        ps_t, r_t = eval_variant(raws_te[key], g_t, "test")
        results["variants_test"][name] = r_t
        arrays[f"{name}_psnr"] = ps_t
        arrays[f"{name}_gate"] = g_t
        log(name, r_t, "test")
        # holdout sanity (skip if smoke to save time? still cheap)
        g_h = gate_arr(kind, "holdout")
        ps_h, r_h = eval_variant(raws_tr[key], g_h, "holdout")
        results["variants_holdout"][name] = {"pooled": r_h["pooled"],
                                             "delta": r_h["vs_base_pooled"]["delta"],
                                             "groups": {g: v["delta"] for g, v in r_h["groups"].items()}}

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"[d5] saved {args.out}", flush=True)
    if args.npz:
        np.savez_compressed(args.npz, **arrays)
        print(f"[d5] saved {args.npz}", flush=True)
    if args.save_heads:
        torch.save({"mse": hmse.state_dict(), "rel2": rel2.state_dict(),
                    "xm": xm, "xs": xs, "d_in": d_in,
                    "extra_mean": em.astype(np.float32), "extra_std": es.astype(np.float32),
                    "best_tau": float(best_tau)},
                   args.save_heads)
        print(f"[d5] saved heads {args.save_heads}", flush=True)


def psnr_on_full_wrap(head, Z, Y0, GT, idxs, device):
    head.eval()
    ps = []
    with torch.inference_mode():
        for i in idxs:
            raw, _ = head(Z[i:i + 1].to(device))
            out = apply_style(Y0[i].float().unsqueeze(0).to(device), raw, None)
            ps.append(float(psnr_per_image(out, GT[i].float().unsqueeze(0).to(device))[0]))
    return np.array(ps), None


if __name__ == "__main__":
    main()
