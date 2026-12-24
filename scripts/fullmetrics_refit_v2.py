"""Full 7-metric suite for P14-refit-v2 from cached test outputs (no backbone forward).

Uses results_E/refit_cache_staged2.pt (test y0, hflip yf, gt) and the per-image
ensemble raw + pdom stored in results_E/p14_refit_v2.npz to reconstruct
base / tta / final predictions and evaluate PSNR, SSIM, LPIPS, Edge-PSNR,
GradSim, UIQM, UCIQE with the same code as probe_p14_fullmetrics.py.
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

from probe_gated_style import apply_style  # noqa: E402
from test_crop_compare_full import (  # noqa: E402
    calculate_psnr, calculate_ssim, edge_psnr, gradient_similarity, uiqm, uciqe,
)

METRICS = ["psnr", "ssim", "lpips", "edge_psnr", "grad_sim", "uiqm", "uciqe"]
GROUPS = ("coral", "uieb", "euvp")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--npz", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--npz-out", type=Path, default=None)
    ap.add_argument("--tau", type=float, default=0.8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    z = np.load(args.npz, allow_pickle=True)
    names = [str(n) for n in z["names"]]
    groups = z["groups"].astype(str)
    pdom = z["pdom"].astype(np.float32)
    ens = z["ens_raw"].astype(np.float32)
    N = len(names) if not args.limit else min(len(names), args.limit)

    print(f"[fm] loading cache {args.cache}", flush=True)
    c = torch.load(args.cache, map_location="cpu", weights_only=False)
    te_names = [str(n) for n in c["te_names"]]
    if te_names != names:
        idx = {n: i for i, n in enumerate(te_names)}
        order = np.array([idx[n] for n in names])
    else:
        order = np.arange(len(names))
    te_y0, te_yf, te_gt = c["te_y0"], c["te_yf"], c["te_gt"]
    print(f"[fm] cache loaded test={len(te_names)} ({time.time()-t0:.0f}s)", flush=True)

    import lpips
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()

    variants = ["base", "tta", "final"]
    rec = {v: {m: np.zeros(N, dtype=np.float64) for m in METRICS} for v in variants}
    with torch.inference_mode():
        for i in range(N):
            j = int(order[i])
            y0 = te_y0[j].float().to(device)
            yf = te_yf[j].float().to(device)
            gt = te_gt[j].float().to(device)
            yt = (0.5 * (y0 + yf)).clamp(0, 1)
            raw = torch.from_numpy(ens[i:i + 1]).to(device)
            g = torch.tensor([1.0 if pdom[i] >= args.tau else 0.0], device=device)
            yfin = apply_style(yt.unsqueeze(0), raw, g)[0].clamp(0, 1)
            preds = {"base": y0.clamp(0, 1), "tta": yt, "final": yfin}
            for v, pred in preds.items():
                r = rec[v]
                r["psnr"][i] = calculate_psnr(pred.unsqueeze(0), gt.unsqueeze(0))
                r["ssim"][i] = calculate_ssim(pred.unsqueeze(0), gt.unsqueeze(0))
                r["lpips"][i] = float(lpips_fn((pred.unsqueeze(0) * 2 - 1),
                                               (gt.unsqueeze(0) * 2 - 1)).item())
                r["edge_psnr"][i] = edge_psnr(pred.unsqueeze(0), gt.unsqueeze(0))
                r["grad_sim"][i] = gradient_similarity(pred.unsqueeze(0), gt.unsqueeze(0))
                p_np = pred.permute(1, 2, 0).cpu().numpy()
                r["uiqm"][i] = uiqm(p_np)
                r["uciqe"][i] = uciqe(p_np)
            if (i + 1) % 100 == 0 or i + 1 == N:
                el = time.time() - t0
                print(f"  [fm] {i+1}/{N} {el:.0f}s eta {el/(i+1)*(N-i-1):.0f}s", flush=True)

    g = groups[:N]

    def boot(base, new, seed=0, nboot=20000):
        d = new - base
        rng = np.random.default_rng(seed)
        nr = len(d)
        pooled = np.zeros(nboot)
        for gg in GROUPS:
            ii = np.where(g == gg)[0]
            if len(ii) == 0:
                continue
            pooled += d[ii][rng.integers(0, len(ii), size=(nboot, len(ii)))].mean(1) * (len(ii) / nr)
        lo, hi = np.percentile(pooled, [2.5, 97.5])
        p = 2 * min((pooled <= 0).mean(), (pooled >= 0).mean())
        return float(d.mean()), [float(lo), float(hi)], float(p)

    res = {"tag": "p14_refit_v2_fullmetrics", "n": N, "tau": args.tau,
           "seconds": round(time.time() - t0, 1), "metrics": {}}
    for m in METRICS:
        b, t, f = rec["base"][m], rec["tta"][m], rec["final"][m]
        ent = {}
        for v, arr in (("base", b), ("tta", t), ("final", f)):
            ent[v] = {"pooled": float(arr.mean()),
                      "groups": {gg: float(arr[g == gg].mean()) for gg in GROUPS}}
        ent["tta"]["delta_vs_base"] = boot(b, t)
        ent["final"]["delta_vs_base"] = boot(b, f)
        ent["final"]["delta_vs_tta"] = boot(t, f)
        res["metrics"][m] = ent
        dv = ent["final"]["delta_vs_base"]
        print(f"[fm] {m:9s} base={b.mean():.5f} tta={t.mean():.5f} final={f.mean():.5f} "
              f"d(base)={dv[0]:+.5f} CI=[{dv[1][0]:+.5f},{dv[1][1]:+.5f}] p={dv[2]:.4f} "
              f"groups={ {k: round(v, 4) for k, v in ent['final']['groups'].items()} }", flush=True)
    res["macro"] = {v: float(np.mean([res["metrics"]["psnr"][v]["groups"][gg] for gg in GROUPS]))
                    for v in variants}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    if args.npz_out:
        arrays = {"names": np.array(names[:N]), "groups": g, "pdom": pdom[:N]}
        for v in variants:
            for m in METRICS:
                arrays[f"{v}_{m}"] = rec[v][m]
        np.savez_compressed(args.npz_out, **arrays)
        print(f"[fm] saved {args.npz_out}", flush=True)
    print(f"[fm] saved {args.out} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
