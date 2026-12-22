"""Gate threshold validation on the internal val split (1352 images).

Reproduces the D6 5-seed DomainClf ensemble from cached train features
(results_E/d3_cache_nores.pt), checks its test pdom against d6_nores.npz,
then runs the P14 pipeline (NORES + hflip TTA + 5-head ensemble, style
applied UNGATED) on val/ and saves per-image arrays.

Final PSNR at any tau: where(pdom >= tau, psnr_style, psnr_tta).
Tau is chosen on val only; test arrays are untouched.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parents[1] / "data" / "video131", HERE.parents[1] / "scripts"):
    if str(_p) not in sys.path and Path(_p).exists():
        sys.path.insert(0, str(_p))

import xbench
from probe_gated_style import GatedStyleHead, apply_style, features_and_y0
from probe_style_extra import LowRankStyleHead
from probe_gated_style_full2 import DomainClf
from test_crop_compare_full import calculate_psnr

GROUPS = ("coral", "uieb", "euvp")
W = {"coral": 74.0, "uieb": 89.0, "euvp": 1189.0}
TAUS = (0.8, 0.85, 0.9, 0.95, 0.97, 0.98, 0.99, 0.995, 0.999, 1.01)


def parse_group(n):
    head = n.split("__", 1)[0]
    if head.startswith("video"):
        return "coral"
    if head.startswith("uieb"):
        return "uieb"
    if head.startswith("euvp"):
        return "euvp"
    return "other"


def wmean(v, grp):
    return float(sum(w * v[grp == g].mean() for g, w in W.items()) / sum(W.values()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--heads42", type=Path, required=True)
    ap.add_argument("--heads123", type=Path, required=True)
    ap.add_argument("--heads_extra", type=Path, required=True)
    ap.add_argument("--heads_d5", type=Path, required=True)
    ap.add_argument("--heads_p9", type=Path, required=True)
    ap.add_argument("--d6_npz", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--npz", type=Path, default=None)
    ap.add_argument("--clf_out", type=Path, default=None)
    ap.add_argument("--holdout_frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--k_dom", type=int, default=5)
    ap.add_argument("--dom_epochs", type=int, default=60)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    device = torch.device(args.device if (torch.cuda.is_available() or args.device == "cpu") else "cpu")
    t0 = time.time()

    c42 = torch.load(args.heads42, map_location="cpu", weights_only=False)
    c123 = torch.load(args.heads123, map_location="cpu", weights_only=False)
    cex = torch.load(args.heads_extra, map_location="cpu", weights_only=False)
    cd5 = torch.load(args.heads_d5, map_location="cpu", weights_only=False)
    cp9 = torch.load(args.heads_p9, map_location="cpu", weights_only=False)
    xm = np.asarray(c42["xm"], dtype=np.float32)
    xs = np.asarray(c42["xs"], dtype=np.float32)
    d_in = int(len(xm))

    heads = {}
    hn = GatedStyleHead(d_in, hid=256, use_gate=False)
    hn.load_state_dict(cp9["neg"])
    heads["neg"] = hn.to(device).eval()
    h123 = GatedStyleHead(d_in, hid=256, use_gate=False)
    st123 = {k: v for k, v in c123["methods"]["mlp"].items() if k.startswith("style.")}
    h123.load_state_dict(st123)
    heads["mlp123"] = h123.to(device).eval()
    hw = GatedStyleHead(d_in, hid=512, use_gate=False)
    hw.load_state_dict(cex["wide"])
    heads["wide"] = hw.to(device).eval()
    hp = LowRankStyleHead(d_in, cex["basis"].float(), hid=256)
    hp.load_state_dict(cex["pca"])
    heads["pca"] = hp.to(device).eval()
    hm = GatedStyleHead(d_in, hid=256, use_gate=False)
    hm.load_state_dict(cd5["mse"])
    heads["mse"] = hm.to(device).eval()
    members = ["neg", "mlp123", "wide", "pca", "mse"]
    xm_t = torch.tensor(xm, device=device)
    xs_t = torch.tensor(xs, device=device)
    print("[gateval] heads ready d_in=%d (%.0fs)" % (d_in, time.time() - t0), flush=True)

    print("[gateval] loading cache " + str(args.cache), flush=True)
    c = torch.load(args.cache, map_location="cpu", weights_only=False)
    tr_groups = np.array(c["tr_groups"])
    te_groups = np.array(c["te_groups"])
    tr_X = np.asarray(c["tr_X"], dtype=np.float32)
    te_X = np.asarray(c["te_X"], dtype=np.float32)
    te_names = [str(x) for x in c["te_names"]]
    for k in ["tr_y0", "tr_gt", "te_y0", "te_gt", "tr_p0", "te_p0"]:
        c.pop(k, None)
    del c
    gc.collect()
    print("[gateval] cache loaded tr_X=%s te_X=%s (%.0fs)" % (tr_X.shape, te_X.shape, time.time() - t0), flush=True)

    Ztr = torch.from_numpy(((tr_X - xm) / xs).astype(np.float32))
    Zte = torch.from_numpy(((te_X - xm) / xs).astype(np.float32))
    rng2 = np.random.default_rng(0)
    hold = np.zeros(len(tr_groups), dtype=bool)
    for gname in GROUPS:
        ids = np.where(tr_groups == gname)[0]
        if len(ids) == 0:
            continue
        rng2.shuffle(ids)
        hold[ids[:max(1, int(args.holdout_frac * len(ids)))]] = True
    fit_idx = np.where(~hold)[0]
    hold_idx = np.where(hold)[0]

    gmap = {"coral": 0, "uieb": 1, "euvp": 2}
    ytr_dom = np.array([gmap[g] for g in tr_groups])
    yte_dom = np.array([gmap[g] for g in te_groups])
    cnt = np.array([max(1, (ytr_dom[fit_idx] == k).sum()) for k in range(3)], dtype=np.float32)
    w_cls = torch.tensor(cnt.sum() / (3.0 * cnt), device=device)
    K = args.k_dom
    de = args.dom_epochs
    sum_t = np.zeros((len(te_groups), 3), dtype=np.float64)
    clf_states = []
    for kk in range(K):
        torch.manual_seed(args.seed + 1000 + 97 * kk)
        clf = DomainClf(d_in).to(device)
        opt = torch.optim.AdamW(clf.parameters(), lr=1e-3, weight_decay=1e-2)
        best = (-1e9, None, -1, 0.0)
        for ep in range(de):
            clf.train()
            perm = torch.randperm(len(fit_idx))
            for s in range(0, len(perm), 64):
                gi = fit_idx[perm[s:s + 64].numpy()]
                loss = F.cross_entropy(clf(Ztr[gi].to(device)),
                                       torch.tensor(ytr_dom[gi], dtype=torch.long, device=device),
                                       weight=w_cls)
                opt.zero_grad()
                loss.backward()
                opt.step()
            if ep % 4 == 3 or ep == de - 1:
                clf.eval()
                with torch.no_grad():
                    lh = clf(Ztr[hold_idx].to(device))
                    ah = lh.argmax(1).cpu().numpy()
                    yh = ytr_dom[hold_idx]
                    bals = [(ah[yh == k] == k).mean() for k in range(3) if (yh == k).any()]
                    bal = float(np.mean(bals))
                    acc = float((ah == yh).mean())
                if bal > best[0]:
                    best = (bal, {k2: v.detach().clone() for k2, v in clf.state_dict().items()}, ep, acc)
        if best[1] is not None:
            clf.load_state_dict(best[1])
        clf.eval()
        with torch.no_grad():
            pt = F.softmax(clf(Zte.to(device)), 1).cpu().numpy()
        sum_t += pt
        clf_states.append({k2: v.detach().cpu() for k2, v in clf.state_dict().items()})
        ta = float((pt.argmax(1) == yte_dom).mean())
        print("[gateval] clf %d hold_bal=%.3f test_acc=%.3f (%.0fs)" % (kk, best[0], ta, time.time() - t0), flush=True)
    pt_m = (sum_t / K).astype(np.float32)
    pdom_te = pt_m[:, :2].sum(1).astype(np.float32)

    z6 = np.load(args.d6_npz, allow_pickle=True)
    d6_names = [str(x) for x in z6["names"]]
    d6_p = z6["pdom"].astype(np.float32)
    repro = {"names_equal": bool(te_names == d6_names)}
    if repro["names_equal"]:
        diff = pdom_te - d6_p
        repro["corr"] = float(np.corrcoef(pdom_te, d6_p)[0, 1])
        repro["mean_abs_diff"] = float(np.abs(diff).mean())
        repro["max_abs_diff"] = float(np.abs(diff).max())
        g_new = pdom_te >= 0.8
        g_old = d6_p >= 0.8
        repro["gate_agree_08"] = float((g_new == g_old).mean())
        repro["gate_new_only"] = int((g_new & ~g_old).sum())
        repro["gate_old_only"] = int((g_old & ~g_new).sum())
    print("[gateval] repro vs d6: " + json.dumps(repro), flush=True)
    if args.clf_out is not None:
        torch.save({"states": clf_states, "xm": xm, "xs": xs, "k_dom": K,
                    "meta": {"seed": args.seed, "holdout_frac": args.holdout_frac,
                             "dom_epochs": de}}, args.clf_out)
        print("[gateval] saved clf ens " + str(args.clf_out), flush=True)

    val_root = args.data / "val"
    all_names = sorted(p.name for p in (val_root / "input").iterdir() if p.is_file())
    val_names = [n for n in all_names if parse_group(n) != "other"]
    N = len(val_names)
    if args.limit:
        N = min(N, args.limit)
    val_names = val_names[:N]
    val_groups = np.array([parse_group(n) for n in val_names])
    print("[gateval] val images=%d groups=%s" % (N, {g: int((val_groups == g).sum()) for g in GROUPS}), flush=True)

    model, meta, kwargs, n_param, _ = xbench.load_model(args.ckpt, device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    feats_all = np.zeros((N, d_in), dtype=np.float32)
    psnr_base = np.zeros(N, dtype=np.float64)
    psnr_tta = np.zeros(N, dtype=np.float64)
    psnr_style = np.zeros(N, dtype=np.float64)
    with torch.inference_mode():
        for i, fname in enumerate(val_names):
            a_np, b_np = xbench.prepare(val_root / "input" / fname, val_root / "target" / fname, "full", 256)
            h, w = a_np.shape[:2]
            x = xbench.to_tensor(xbench.pad_to(a_np)).unsqueeze(0).to(device)
            gt = xbench.to_tensor(xbench.pad_to(b_np)).unsqueeze(0).to(device)[:, :, :h, :w].float()
            feats, y0 = features_and_y0(model, x)
            y0 = y0.float().clamp(0, 1)
            yf = model(x.flip(-1)).clamp(0, 1).flip(-1)
            yt = (0.5 * (y0 + yf)).clamp(0, 1)
            y0_c = y0[:, :, :h, :w].float()
            yt_c = yt[:, :, :h, :w].float()
            f = feats.float()[0].cpu().numpy()
            feats_all[i] = f
            z = (feats.float() - xm_t) / xs_t
            raw = torch.stack([heads[m](z)[0] for m in members], 0).mean(0)
            yst = apply_style(yt, raw, None)[:, :, :h, :w].float().clamp(0, 1)
            psnr_base[i] = calculate_psnr(y0_c, gt)
            psnr_tta[i] = calculate_psnr(yt_c, gt)
            psnr_style[i] = calculate_psnr(yst, gt)
            if (i + 1) % 50 == 0:
                el = time.time() - t0
                print("  [%d/%d] %.0fs eta %.0fs" % (i + 1, N, el, el / (i + 1) * (N - i - 1)), flush=True)

    Zval = torch.from_numpy(((feats_all - xm) / xs).astype(np.float32)).to(device)
    sv = np.zeros((N, 3), dtype=np.float64)
    with torch.inference_mode():
        for st in clf_states:
            clf = DomainClf(d_in).to(device)
            clf.load_state_dict(st)
            clf.eval()
            sv += F.softmax(clf(Zval), 1).cpu().numpy()
    pdom_val = (sv / K)[:, :2].sum(1).astype(np.float32)
    print("[gateval] val pdom open@0.8=%d by group=%s" % (int((pdom_val >= 0.8).sum()),
          {g: int(((pdom_val >= 0.8) & (val_groups == g)).sum()) for g in GROUPS}), flush=True)

    def tau_eval(tau):
        v = np.where(pdom_val >= tau, psnr_style, psnr_tta)
        return float(wmean(v, val_groups)), {g: float(v[val_groups == g].mean()) for g in GROUPS}, v

    base_w = wmean(psnr_base, val_groups)
    tta_w = wmean(psnr_tta, val_groups)
    style_w = wmean(psnr_style, val_groups)
    ref_w, ref_g, _ = tau_eval(0.8)
    print("[gateval] val weighted base=%.4f tta=%.4f style_ungated=%.4f tau0.8=%.4f" % (base_w, tta_w, style_w, ref_w), flush=True)
    table = []
    for tau in TAUS:
        wv, gv, _ = tau_eval(tau)
        row = {"tau": float(tau), "weighted": wv, "d_vs_ta8": wv - ref_w,
               "groups": gv, "d_groups": {g: gv[g] - ref_g[g] for g in GROUPS},
               "open_frac": {g: float((pdom_val[val_groups == g] >= tau).mean()) for g in GROUPS}}
        table.append(row)
        print("[tau %.3f] weighted %.4f d=%+.4f open=%s" % (tau, wv, wv - ref_w,
              {g: round(row["open_frac"][g], 3) for g in GROUPS}), flush=True)

    res = {"tag": "gate_val_p14", "val_images": N, "seconds": round(time.time() - t0, 1),
           "repro_vs_d6": repro, "val_weighted": {"base": base_w, "tta": tta_w, "style_ungated": style_w},
           "tau_table": table}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("[gateval] saved " + str(args.out), flush=True)
    if args.npz is not None:
        np.savez_compressed(args.npz, names=np.array(val_names), groups=val_groups,
                            pdom=pdom_val, psnr_base=psnr_base, psnr_tta=psnr_tta,
                            psnr_style=psnr_style)
        print("[gateval] saved " + str(args.npz), flush=True)


if __name__ == "__main__":
    main()
