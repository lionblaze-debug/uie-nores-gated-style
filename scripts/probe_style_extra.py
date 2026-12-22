"""D4: extra style-head probes on the cached full-image data (NORES).

Cheap follow-ups that reuse `d3_cache_nores.pt` (no new image forwards):
  A. source-tag-free reliability gate g_rel(f):
       - cross-fitted (K-fold) style-MLP deltas on the probe-train set give an
         unbiased per-image label y = [Delta PSNR > 0.02];
       - a small MLP predicts p(helpful) from frozen features;
       - evaluated soft/hard, alone and multiplied with the domain gate.
  B. richer style heads:
       - wide: hidden 512 residual-affine MLP (same objective);
       - pca: residual-affine constrained to the top-k uncentred PCA directions
         of per-image oracle affine residuals (fit on probe-train only).
All variants are evaluated on holdout (model/threshold selection) and on the
full-image test split with paired stratified bootstrap CIs.
"""
from __future__ import annotations

import argparse
import collections
import json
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
from probe_gated_style import (  # noqa: E402
    GatedStyleHead, apply_style, features_and_y0, stratified_boot,
)
from probe_gated_style_full import batch_crops, psnr_on_full, summarize  # noqa: E402
from probe_gated_style_full2 import DomainClf  # noqa: E402
from train_rgb_v7 import gradient_loss  # noqa: E402


class LowRankStyleHead(nn.Module):
    """Residual affine constrained to span(basis) (basis: [12,k])."""

    def __init__(self, d_in, basis, hid=256):
        super().__init__()
        self.register_buffer("basis", basis.float().contiguous())
        k = basis.shape[1]
        self.net = nn.Sequential(
            nn.Linear(d_in, hid), nn.SiLU(inplace=True), nn.Dropout(0.1),
            nn.Linear(hid, hid // 2), nn.SiLU(inplace=True), nn.Dropout(0.1),
            nn.Linear(hid // 2, k))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        c = self.net(x)
        raw = c @ self.basis.t()
        g = x.new_ones(x.shape[0])
        return raw, g


class RelGate(nn.Module):
    def __init__(self, d_in, hid=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hid), nn.SiLU(inplace=True), nn.Dropout(0.2),
            nn.Linear(hid, hid // 2), nn.SiLU(inplace=True), nn.Dropout(0.2),
            nn.Linear(hid // 2, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--load-heads", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--npz", type=Path, default=None)
    ap.add_argument("--tag", default="nores")
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--oof-epochs", type=int, default=22)
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--pca-k", type=int, default=8)
    ap.add_argument("--holdout-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--skip-new-heads", action="store_true")
    ap.add_argument("--save-heads", type=Path, default=None)
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    t0 = time.time()
    print(f"[d4] loading cache {args.cache}", flush=True)
    c = torch.load(args.cache, map_location="cpu", weights_only=False)
    tr_names = list(c["tr_names"]); tr_groups = np.array(c["tr_groups"])
    te_names = list(c["te_names"]); te_groups = np.array(c["te_groups"])
    tr_X = c["tr_X"].astype(np.float32); te_X = c["te_X"].astype(np.float32)
    tr_y0, tr_gt, tr_p0 = c["tr_y0"], c["tr_gt"], c["tr_p0"].astype(np.float64)
    te_y0, te_gt, te_p0 = c["te_y0"], c["te_gt"], c["te_p0"].astype(np.float64)

    hc = torch.load(args.load_heads, map_location="cpu", weights_only=False)
    xm = np.asarray(hc["xm"], dtype=np.float32); xs = np.asarray(hc["xs"], dtype=np.float32)
    Ztr = torch.from_numpy(((tr_X - xm) / xs).astype(np.float32))
    Zte = torch.from_numpy(((te_X - xm) / xs).astype(np.float32))
    d_in = int(Ztr.shape[1])
    heads = {}
    for m, sd in hc["methods"].items():
        h = GatedStyleHead(d_in, hid=int(hc.get("hid", 256)), use_gate=(m == "gate")).to(device)
        h.load_state_dict(sd); h.force_open = False
        heads[m] = h
    print(f"[d4] loaded heads {list(heads)} cache={time.time()-t0:.0f}s", flush=True)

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

    # ---------------- domain classifier (same recipe as full2) ----------------
    gmap = {"coral": 0, "uieb": 1, "euvp": 2}
    ytr_dom = np.array([gmap[g] for g in tr_groups])
    yte_dom = np.array([gmap[g] for g in te_groups])
    clf = DomainClf(d_in).to(device)
    cnt = np.array([max(1, (ytr_dom[fit_idx] == k).sum()) for k in range(3)], dtype=np.float32)
    w_cls = torch.tensor(cnt.sum() / (3.0 * cnt), device=device)
    opt_c = torch.optim.AdamW(clf.parameters(), lr=1e-3, weight_decay=1e-2)
    best_c = (-1e9, None, -1)
    for ep in range(60):
        clf.train()
        perm = torch.randperm(len(fit_idx))
        for s in range(0, len(perm), 64):
            gi = fit_idx[perm[s:s + 64].numpy()]
            loss = F.cross_entropy(clf(Ztr[gi].to(device)),
                                    torch.tensor(ytr_dom[gi], dtype=torch.long, device=device),
                                    weight=w_cls)
            opt_c.zero_grad(); loss.backward(); opt_c.step()
        if ep % 4 == 3 or ep == 59:
            clf.eval()
            with torch.no_grad():
                lh = clf(Ztr[hold_idx].to(device))
                ah = lh.argmax(1).cpu().numpy(); yh = ytr_dom[hold_idx]
                bal = float(np.mean([(ah[yh == k] == k).mean()
                                     for k in range(3) if (yh == k).any()]))
            if bal > best_c[0]:
                best_c = (bal, {k: v.detach().clone() for k, v in clf.state_dict().items()}, ep)
    if best_c[1] is not None:
        clf.load_state_dict(best_c[1])
    clf.eval()
    with torch.no_grad():
        ph = F.softmax(clf(Ztr[hold_idx].to(device)), 1).cpu().numpy()
        pt = F.softmax(clf(Zte.to(device)), 1).cpu().numpy()
    pdom_h = ph[:, :2].sum(1).astype(np.float32)   # non-EUVP probability
    pdom_t = pt[:, :2].sum(1).astype(np.float32)
    print(f"[d4] dom clf holdout bal_acc={best_c[0]:.3f} test argmax acc="
          f"{float((pt.argmax(1)==yte_dom).mean()):.3f} ({time.time()-t0:.0f}s)", flush=True)

    # ---------------- OOF deltas -> reliability gate ----------------
    rng_f = np.random.default_rng(args.seed + 7)
    fold_id = np.full(len(tr_names), -1, dtype=int)
    for gname in ("coral", "uieb", "euvp"):
        ids = fit_idx[fit_groups == gname].copy()
        rng_f.shuffle(ids)
        for j, i in enumerate(ids):
            fold_id[i] = j % args.folds
    oof_delta = np.full(len(tr_names), np.nan, dtype=np.float64)

    def train_plain(head, train_idx, epochs, seed):
        torch.manual_seed(seed); np.random.seed(seed)
        opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-3)
        rngt = np.random.default_rng(seed)
        for ep in range(epochs):
            head.train()
            perm = rngt.permutation(train_idx)
            for s in range(0, len(perm), 32):
                gi = perm[s:s + 32]
                yb, gb = batch_crops(tr_y0, tr_gt, gi, args.crop, rngt, device)
                raw, g = head(Ztr[gi].to(device))
                out = apply_style(yb, raw, g)
                loss = F.l1_loss(out, gb) + 0.1 * gradient_loss(out, gb)
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                opt.step()
        return head

    for k in range(args.folds):
        val_idx = np.where((fold_id == k) & (~hold))[0]
        tr_idx = np.where((fold_id != k) & (~hold))[0]
        if len(val_idx) == 0 or len(tr_idx) == 0:
            continue
        h = GatedStyleHead(d_in, hid=256, use_gate=False).to(device)
        train_plain(h, tr_idx, args.oof_epochs, args.seed + 31 * k)
        ps, _ = psnr_on_full(h, Ztr, tr_y0, tr_gt, val_idx, device)
        oof_delta[val_idx] = ps - tr_p0[val_idx]
        print(f"  [oof fold {k}] n_val={len(val_idx)} mean_delta={float((ps-tr_p0[val_idx]).mean()):+.3f} "
              f"frac_pos={float(((ps-tr_p0[val_idx])>0.02).mean()):.2f} ({time.time()-t0:.0f}s)", flush=True)

    oof_idx = np.where(~np.isnan(oof_delta))[0]
    y_pos = (oof_delta[oof_idx] > 0.02).astype(np.float32)
    rel = RelGate(d_in).to(device)
    n_pos = max(1.0, float(y_pos.sum())); n_neg = max(1.0, float(len(y_pos) - y_pos.sum()))
    pos_w = torch.tensor(min(5.0, max(0.2, n_neg / n_pos)), device=device)
    opt_r = torch.optim.AdamW(rel.parameters(), lr=1e-3, weight_decay=1e-2)
    for ep in range(args.epochs if not args.smoke else 4):
        rel.train()
        perm = np.random.default_rng(args.seed + ep).permutation(len(oof_idx))
        for s in range(0, len(perm), 64):
            gi = oof_idx[perm[s:s + 64]]
            logits = rel(Ztr[gi].to(device))
            yb = torch.tensor((oof_delta[gi] > 0.02).astype(np.float32), device=device)
            loss = F.binary_cross_entropy_with_logits(logits, yb, pos_weight=pos_w)
            opt_r.zero_grad(); loss.backward(); opt_r.step()
    rel.eval()
    with torch.no_grad():
        prel_h = torch.sigmoid(rel(Ztr[hold_idx].to(device))).cpu().numpy().astype(np.float32)
        prel_t = torch.sigmoid(rel(Zte.to(device))).cpu().numpy().astype(np.float32)
    print(f"[d4] rel gate: n_oof={len(oof_idx)} pos_rate={float(y_pos.mean()):.3f} "
          f"holdout p mean={prel_h.mean():.3f} test p mean={prel_t.mean():.3f} "
          f"test by group={ {g: round(float(prel_t[te_groups==g].mean()),3) for g in ('coral','uieb','euvp')} } "
          f"({time.time()-t0:.0f}s)", flush=True)

    # ---------------- new style heads ----------------
    new_heads = {}
    info = {"pca_explained": None, "pca_k": args.pca_k}
    if not args.skip_new_heads and args.epochs >= 3:
        # wide
        torch.manual_seed(args.seed + 500)
        hw = GatedStyleHead(d_in, hid=512, use_gate=False).to(device)
        best = (-1e9, None, -1)
        rngt = np.random.default_rng(args.seed + 501)
        optw = torch.optim.AdamW(hw.parameters(), lr=1e-3, weight_decay=1e-3)
        for ep in range(args.epochs):
            hw.train()
            perm = rngt.permutation(fit_idx)
            for s in range(0, len(perm), 32):
                gi = perm[s:s + 32]
                yb, gb = batch_crops(tr_y0, tr_gt, gi, args.crop, rngt, device)
                raw, g = hw(Ztr[gi].to(device))
                out = apply_style(yb, raw, g)
                loss = F.l1_loss(out, gb) + 0.1 * gradient_loss(out, gb)
                optw.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(hw.parameters(), 1.0); optw.step()
            if ep % 2 == 1 or ep == args.epochs - 1:
                hp, _ = psnr_on_full(hw, Ztr, tr_y0, tr_gt, hold_idx, device)
                if float(hp.mean()) > best[0]:
                    best = (float(hp.mean()), {k: v.detach().clone() for k, v in hw.state_dict().items()}, ep)
        if best[1]:
            hw.load_state_dict(best[1])
        new_heads["wide"] = hw
        print(f"[d4] wide head holdout {best[0]:.3f} @ep{best[2]+1} ({time.time()-t0:.0f}s)", flush=True)

        # pca basis from oracle affine residuals of fit images
        eye = torch.eye(3, device=device)
        raws = []
        with torch.inference_mode():
            for j in fit_idx:
                y0 = tr_y0[j].float().to(device); gt = tr_gt[j].float().to(device)
                hh, ww = y0.shape[-2:]; ss = min(256, hh, ww)
                tp, lf = (hh - ss) // 2, (ww - ss) // 2
                Y = y0[:, tp:tp + ss, lf:lf + ss].reshape(3, -1)
                G = gt[:, tp:tp + ss, lf:lf + ss].reshape(3, -1)
                A = torch.cat([Y.t(), torch.ones(Y.shape[1], 1, device=device)], 1)
                T = torch.linalg.solve(A.t() @ A + 1e-4 * torch.eye(4, device=device), A.t() @ G.t())
                M = T[:3, :].t();
                rawM = torch.atanh(((M - eye) / 0.8).clamp(-0.999, 0.999))
                rawb = torch.atanh((T[3, :] / 0.3).clamp(-0.999, 0.999))
                raws.append(torch.cat([rawM.flatten(), rawb]).cpu())
        R = torch.stack(raws).float()              # [n,12]
        R = R - R.mean(0, keepdim=True)            # centre for directions
        _, S, Vt = torch.linalg.svd(R, full_matrices=False)
        V = Vt[:args.pca_k].t().contiguous()       # [12,k]
        info["pca_explained"] = float((S[:args.pca_k] ** 2).sum() / (S ** 2).sum())
        info["pca_variance"] = [float(x) for x in (S[:args.pca_k] ** 2 / (S ** 2).sum())]
        print(f"[d4] pca top{args.pca_k} explained={info['pca_explained']:.3f}", flush=True)
        torch.manual_seed(args.seed + 600)
        hpca = LowRankStyleHead(d_in, V, hid=256).to(device)
        best = (-1e9, None, -1); rngt = np.random.default_rng(args.seed + 601)
        optp = torch.optim.AdamW(hpca.parameters(), lr=1e-3, weight_decay=1e-3)
        for ep in range(args.epochs):
            hpca.train()
            perm = rngt.permutation(fit_idx)
            for s in range(0, len(perm), 32):
                gi = perm[s:s + 32]
                yb, gb = batch_crops(tr_y0, tr_gt, gi, args.crop, rngt, device)
                raw, g = hpca(Ztr[gi].to(device))
                out = apply_style(yb, raw, g)
                loss = F.l1_loss(out, gb) + 0.1 * gradient_loss(out, gb)
                optp.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(hpca.parameters(), 1.0); optp.step()
            if ep % 2 == 1 or ep == args.epochs - 1:
                hp, _ = psnr_on_full(hpca, Ztr, tr_y0, tr_gt, hold_idx, device)
                if float(hp.mean()) > best[0]:
                    best = (float(hp.mean()), {k: v.detach().clone() for k, v in hpca.state_dict().items()}, ep)
        if best[1]:
            hpca.load_state_dict(best[1])
        new_heads["pca"] = hpca
        print(f"[d4] pca head holdout {best[0]:.3f} @ep{best[2]+1} ({time.time()-t0:.0f}s)", flush=True)

    all_heads = dict(heads); all_heads.update(new_heads)

    # ---------------- evaluation helpers ----------------
    def eval_variant(name, head, fn, split):
        if split == "test":
            Z, Y0, GT, P0, grp = Zte, te_y0, te_gt, te_p0, te_groups
            pdom, prel = pdom_t, prel_t
            idxs = np.arange(len(te_names))
        else:
            Z, Y0, GT, P0, grp = Ztr, tr_y0, tr_gt, tr_p0, tr_groups
            pdom = np.ones(len(tr_names), dtype=np.float32); pdom[hold_idx] = pdom_h
            prel = np.ones(len(tr_names), dtype=np.float32); prel[hold_idx] = prel_h
            idxs = hold_idx
        head.eval()
        ps, gs = [], []
        with torch.no_grad():
            for j in idxs:
                raw, gh = head(Z[j:j + 1].to(device))
                gv = fn(gh, float(pdom[j]), float(prel[j]))
                if not torch.is_tensor(gv):
                    gv = torch.tensor(gv, device=gh.device)
                gv = gv.reshape(-1)
                out = apply_style(Y0[j].float().unsqueeze(0).to(device), raw, gv)
                ps.append(float(psnr_per_image(out, GT[j].float().unsqueeze(0).to(device))[0]))
                gs.append(float(gv.item()))
        ps = np.array(ps); gs = np.array(gs)
        res = summarize(P0[idxs], ps, grp[idxs])
        res["gate_mean"] = {g: float(gs[grp[idxs] == g].mean()) for g in ("coral", "uieb", "euvp")}
        return ps, gs, res

    # hard reliability thresholds chosen on holdout (equal-domain-weight delta)
    def dom_balanced(res):
        vals = [v["delta"] for v in res["groups"].values()]
        return float(np.mean(vals))

    results = {"tag": args.tag, "cache": str(args.cache), "protocol": "full",
               "test": len(te_names), "train": len(tr_names),
               "baseline": {"psnr": float(te_p0.mean()),
                            "groups": {g: float(te_p0[te_groups == g].mean())
                                       for g in ("coral", "uieb", "euvp")}},
               "info": info, "domain_clf": {"holdout_bal_acc": float(best_c[0]),
                                            "test_acc": float((pt.argmax(1) == yte_dom).mean())},
               "rel_gate": {"n_oof": int(len(oof_idx)), "pos_rate": float(y_pos.mean()),
                            "test_mean_p": float(prel_t.mean()),
                            "test_p_by_group": {g: float(prel_t[te_groups == g].mean())
                                                for g in ("coral", "uieb", "euvp")}},
               "variants_test": {}, "variants_holdout": {}, "thresholds": {}}
    arrays = {"groups": te_groups, "names": np.array(te_names), "base": te_p0,
              "pdom": pdom_t, "prel": prel_t, "oof_delta": oof_delta}

    def log(name, res, split):
        print(f"[d4] {split:7s} {name:28s} pooled {res['pooled']:.4f} "
              f"d={res['vs_base_pooled']['delta']:+.4f} "
              f"CI[{res['vs_base_pooled']['ci95'][0]:+.4f},{res['vs_base_pooled']['ci95'][1]:+.4f}] "
              f"p={res['vs_base_pooled']['p']:.4f} "
              f"{ {g: round(v['delta'],3) for g,v in res['groups'].items()} } "
              f"gate={ {g: round(v,2) for g,v in res['gate_mean'].items()} }", flush=True)

    # choose hard threshold tau for reliability gate on holdout (MLP head)
    if len(prel_h) > 0:
        hres = []
        for tau in (0.25, 0.35, 0.45, 0.50, 0.55, 0.65, 0.75):
            _, _, r = eval_variant(f"mlp_rel_hard_t{tau}", all_heads["mlp"],
                                    lambda gh, pd, pr, t=tau: torch.tensor(float(pr >= t), device=gh.device),
                                    "holdout")
            hres.append((dom_balanced(r), r["pooled"], tau))
        best_tau = max(hres)[2]
        results["thresholds"]["rel_tau"] = {"best_by_holdout_balanced": best_tau,
                                            "holdout_table": [(t, round(a, 4), round(b, 4))
                                                              for a, b, t in hres]}
        print(f"[d4] rel hard tau selected on holdout: {best_tau} (table {[(t,round(a,3)) for a,b,t in hres]})",
              flush=True)

    def specs_for(hname):
        is_gate = hname == "gate"
        sp = [
            (f"{hname}_ungated", lambda gh, pd, pr: (gh if is_gate else torch.ones_like(gh))),
            (f"{hname}_dom_soft", lambda gh, pd, pr: (gh if is_gate else torch.ones_like(gh)) * pd),
            (f"{hname}_rel_soft", lambda gh, pd, pr: (gh if is_gate else torch.ones_like(gh)) * pr),
            (f"{hname}_rel_hard", lambda gh, pd, pr: (gh if is_gate else torch.ones_like(gh))
             * float(pr >= results["thresholds"].get("rel_tau", {"best_by_holdout_balanced": 0.5})["best_by_holdout_balanced"])),
            (f"{hname}_dom_rel_soft", lambda gh, pd, pr: (gh if is_gate else torch.ones_like(gh)) * pd * pr),
            (f"{hname}_dom_rel_hard", lambda gh, pd, pr: (gh if is_gate else torch.ones_like(gh))
             * pd * float(pr >= results["thresholds"].get("rel_tau", {"best_by_holdout_balanced": 0.5})["best_by_holdout_balanced"])),
            (f"{hname}_dom_oracle", lambda gh, pd, pr: (gh if is_gate else torch.ones_like(gh)) * 0.0),
        ]
        return sp

    for hname, head in all_heads.items():
        for vname, fn in specs_for(hname):
            if vname.endswith("dom_oracle"):
                continue
            ps_h, gs_h, r_h = eval_variant(vname, head, fn, "holdout")
            results["variants_holdout"][vname] = {"pooled": r_h["pooled"], "delta": r_h["delta"],
                                                  "groups": {g: v["delta"] for g, v in r_h["groups"].items()}}
            ps_t, gs_t, r_t = eval_variant(vname, head, fn, "test")
            results["variants_test"][vname] = r_t
            arrays[f"{vname}_psnr"] = ps_t
            arrays[f"{vname}_gate"] = gs_t
            log(vname, r_t, "test")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"[d4] saved {args.out}", flush=True)
    if args.npz:
        np.savez_compressed(args.npz, **arrays)
        print(f"[d4] saved {args.npz}", flush=True)
    if args.save_heads:
        torch.save({"basis": (new_heads["pca"].basis.cpu() if "pca" in new_heads else None),
                    "wide": (new_heads["wide"].state_dict() if "wide" in new_heads else None),
                    "pca": (new_heads["pca"].state_dict() if "pca" in new_heads else None),
                    "rel": rel.state_dict(), "xm": xm, "xs": xs, "d_in": d_in},
                   args.save_heads)
        print(f"[d4] saved heads {args.save_heads}", flush=True)


if __name__ == "__main__":
    main()
