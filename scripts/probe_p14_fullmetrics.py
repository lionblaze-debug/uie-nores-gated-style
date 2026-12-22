"""P14 full metric suite (PSNR, SSIM, LPIPS, Edge-PSNR, GradSim, UIQM, UCIQE).

Same evaluation protocol as probe_tta_style.py (full-resolution 1352 pairs,
hflip TTA + neg_repl42 5-head ensemble + domain gate pdom>=tau), but records
all seven metrics for base (NORES y0), tta (hflip mean) and final (gated
style).  Outputs json summary with paired stratified bootstrap CI vs base and
npz with per-image arrays (re-usable for significance tests).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parents[1] / "data" / "video131", HERE.parents[1] / "scripts"):
    if str(_p) not in sys.path and Path(_p).exists():
        sys.path.insert(0, str(_p))

import xbench  # noqa: E402
from probe_gated_style import GatedStyleHead, apply_style, features_and_y0  # noqa: E402
from probe_style_extra import LowRankStyleHead  # noqa: E402
from test_crop_compare_full import (  # noqa: E402
    calculate_psnr, calculate_ssim, edge_psnr, gradient_similarity, uiqm, uciqe,
)

METRICS = ["psnr", "ssim", "lpips", "edge_psnr", "grad_sim", "uiqm", "uciqe"]
GROUPS = ("coral", "uieb", "euvp")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--heads42", type=Path, required=True)
    ap.add_argument("--heads123", type=Path, required=True)
    ap.add_argument("--heads_extra", type=Path, required=True)
    ap.add_argument("--heads_d5", type=Path, required=True)
    ap.add_argument("--heads_p9", type=Path, required=True)
    ap.add_argument("--d6_npz", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--npz", type=Path, default=None)
    ap.add_argument("--tau", type=float, default=0.8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=20000)
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    model, meta, kwargs, n_param, _ = xbench.load_model(args.ckpt, device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    c42 = torch.load(args.heads42, map_location="cpu", weights_only=False)
    c123 = torch.load(args.heads123, map_location="cpu", weights_only=False)
    cex = torch.load(args.heads_extra, map_location="cpu", weights_only=False)
    cd5 = torch.load(args.heads_d5, map_location="cpu", weights_only=False)
    cp9 = torch.load(args.heads_p9, map_location="cpu", weights_only=False)
    xm = np.asarray(c42["xm"], dtype=np.float32)
    xs = np.asarray(c42["xs"], dtype=np.float32)
    d_in = int(len(xm))
    print(f"[p14m] heads keys: c42={list(c42.get('methods',{}).keys())} "
          f"c123={list(c123.get('methods',{}).keys())} cex={list(cex.keys())[:8]} "
          f"cd5={list(cd5.keys())[:8]} cp9={list(cp9.keys())[:8]}", flush=True)

    heads = {}
    hn = GatedStyleHead(d_in, hid=256, use_gate=False)
    hn.load_state_dict(cp9["neg"]); heads["neg"] = hn.to(device).eval()
    h123 = GatedStyleHead(d_in, hid=256, use_gate=False)
    h123.load_state_dict({k: v for k, v in c123["methods"]["mlp"].items()
                          if k.startswith("style.")})
    heads["mlp123"] = h123.to(device).eval()
    hw = GatedStyleHead(d_in, hid=512, use_gate=False)
    hw.load_state_dict(cex["wide"]); heads["wide"] = hw.to(device).eval()
    hp = LowRankStyleHead(d_in, cex["basis"].float(), hid=256)
    hp.load_state_dict(cex["pca"]); heads["pca"] = hp.to(device).eval()
    hm = GatedStyleHead(d_in, hid=256, use_gate=False)
    hm.load_state_dict(cd5["mse"]); heads["mse"] = hm.to(device).eval()
    members = ["neg", "mlp123", "wide", "pca", "mse"]
    xm_t = torch.tensor(xm, device=device)
    xs_t = torch.tensor(xs, device=device)

    import lpips
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()

    z6 = np.load(args.d6_npz, allow_pickle=True)
    names = [str(n) for n in z6["names"]]
    grp = z6["groups"].astype(str)
    pdom = z6["pdom"].astype(np.float32)
    N = len(names)
    if args.limit:
        N = min(N, args.limit)
    print(f"[p14m] test={N} open={int((pdom[:N] >= args.tau).sum())} "
          f"({time.time()-t0:.0f}s)", flush=True)

    variants = ["base", "tta", "final"]
    rec = {v: {m: np.zeros(N, dtype=np.float64) for m in METRICS} for v in variants}
    with torch.inference_mode():
        for i, fname in enumerate(names[:N]):
            a_np, b_np = xbench.prepare(args.data / "test/input" / fname,
                                        args.data / "test/target" / fname, "full", 256)
            h, w = a_np.shape[:2]
            x = xbench.to_tensor(xbench.pad_to(a_np)).unsqueeze(0).to(device)
            gt = xbench.to_tensor(xbench.pad_to(b_np)).unsqueeze(0).to(device)[:, :, :h, :w].float()
            feats, y0 = features_and_y0(model, x)
            y0 = y0.float().clamp(0, 1)
            yf = model(x.flip(-1)).clamp(0, 1).flip(-1)
            yt = (0.5 * (y0 + yf)).clamp(0, 1)
            yt_c = yt[:, :, :h, :w].float()
            y0_c = y0[:, :, :h, :w].float()
            if pdom[i] >= args.tau:
                z = (feats.float() - xm_t) / xs_t
                raw = torch.stack([heads[m](z)[0] for m in members], 0).mean(0)
                yfin = apply_style(yt, raw, None)[:, :, :h, :w].float().clamp(0, 1)
            else:
                yfin = yt_c
            for v, pred in (("base", y0_c), ("tta", yt_c), ("final", yfin)):
                r = rec[v]
                r["psnr"][i] = calculate_psnr(pred, gt)
                r["ssim"][i] = calculate_ssim(pred, gt)
                r["lpips"][i] = float(lpips_fn(pred * 2 - 1, gt * 2 - 1).item())
                r["edge_psnr"][i] = edge_psnr(pred, gt)
                r["grad_sim"][i] = gradient_similarity(pred, gt)
                p_np = pred[0].permute(1, 2, 0).cpu().numpy()
                r["uiqm"][i] = uiqm(p_np)
                r["uciqe"][i] = uciqe(p_np)
            if (i + 1) % 50 == 0 or i + 1 == N:
                el = time.time() - t0
                print(f"  [{i+1}/{N}] {el:.0f}s eta {el/(i+1)*(N-i-1):.0f}s", flush=True)

    def boot(base, new, g):
        d = new - base
        rng = np.random.default_rng(0)
        nr = len(d)
        pooled = np.zeros(args.n_boot)
        for gg in GROUPS:
            ii = np.where(g == gg)[0]
            if len(ii) == 0:
                continue
            pooled += d[ii][rng.integers(0, len(ii), size=(args.n_boot, len(ii)))].mean(1) \
                * (len(ii) / nr)
        lo, hi = np.percentile(pooled, [2.5, 97.5])
        p = 2 * min((pooled <= 0).mean(), (pooled >= 0).mean())
        return float(d.mean()), [float(lo), float(hi)], float(p)

    g = grp[:N]
    res = {"tag": "p14_fullmetrics", "n": N, "tau": args.tau,
           "seconds": round(time.time() - t0, 1), "metrics": {}}
    for m in METRICS:
        b = rec["base"][m]
        t = rec["tta"][m]
        f = rec["final"][m]
        ent = {}
        for v, arr in (("base", b), ("tta", t), ("final", f)):
            ent[v] = {"pooled": float(arr.mean()),
                      "groups": {gg: float(arr[g == gg].mean()) for gg in GROUPS}}
        ent["tta"]["delta_vs_base"] = boot(b, t, g)
        ent["final"]["delta_vs_base"] = boot(b, f, g)
        ent["final"]["delta_vs_tta"] = boot(t, f, g)
        res["metrics"][m] = ent
        print(f"[p14m] {m:9s} base={b.mean():.5f} tta={t.mean():.5f} final={f.mean():.5f} "
              f"d(base)={ent['final']['delta_vs_base'][0]:+.5f} "
              f"CI=[{ent['final']['delta_vs_base'][1][0]:+.5f},{ent['final']['delta_vs_base'][1][1]:+.5f}] "
              f"p={ent['final']['delta_vs_base'][2]:.4f} groups={ {k: round(v,4) for k,v in ent['final']['groups'].items()} }",
              flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    if args.npz:
        arrays = {"names": np.array(names[:N]), "groups": g, "pdom": pdom[:N]}
        for v in variants:
            for m in METRICS:
                arrays[f"{v}_{m}"] = rec[v][m]
        np.savez_compressed(args.npz, **arrays)
        print(f"[p14m] saved {args.npz}", flush=True)
    print(f"[p14m] saved {args.out} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
