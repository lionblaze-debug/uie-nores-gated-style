"""Evaluate the UIEB-specialist NORES checkpoint with the full 7-metric suite
on the 89 UIEB test pairs, using the exact P14 protocol (pad_to /8, clamp).

Used to build the routed "P14 + UIEB expert" per-image metric table for the
non-UIEB images from results_E/p14_fullmetrics.npz.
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
for _p in (HERE, HERE.parents[1] / "data" / "video131"):
    if str(_p) not in sys.path and Path(_p).exists():
        sys.path.insert(0, str(_p))

import xbench  # noqa: E402
from test_crop_compare_full import (  # noqa: E402
    calculate_psnr, calculate_ssim, edge_psnr, gradient_similarity, uiqm, uciqe,
)

METRICS = ["psnr", "ssim", "lpips", "edge_psnr", "grad_sim", "uiqm", "uciqe"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--names-npz", type=Path, required=True,
                    help="results_E/d6_nores.npz (canonical test name/group order)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--npz", type=Path, default=None)
    ap.add_argument("--prefix", default="uieb")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    model, meta, kw, n_param, _ = xbench.load_model(args.ckpt, device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    print(f"[expertrm] loaded params={n_param/1e6:.3f}M meta={meta} ({time.time()-t0:.0f}s)", flush=True)

    z = np.load(args.names_npz, allow_pickle=True)
    all_names = [str(n) for n in z["names"]]
    names = [n for n in all_names if n.startswith(args.prefix)]
    print(f"[expertrm] {len(names)}/{len(all_names)} names with prefix={args.prefix}", flush=True)

    import lpips
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()

    N = len(names)
    rec = {m: np.zeros(N, dtype=np.float64) for m in METRICS}
    with torch.inference_mode():
        for i, fname in enumerate(names):
            a_np, b_np = xbench.prepare(args.data / "test/input" / fname,
                                        args.data / "test/target" / fname, "full", 256)
            h, w = a_np.shape[:2]
            x = xbench.to_tensor(xbench.pad_to(a_np)).unsqueeze(0).to(device)
            gt = xbench.to_tensor(xbench.pad_to(b_np)).unsqueeze(0).to(device)[:, :, :h, :w].float()
            pred = model(x)[:, :, :h, :w].float().clamp(0.0, 1.0)
            rec["psnr"][i] = calculate_psnr(pred, gt)
            rec["ssim"][i] = calculate_ssim(pred, gt)
            rec["lpips"][i] = float(lpips_fn(pred * 2 - 1, gt * 2 - 1).item())
            rec["edge_psnr"][i] = edge_psnr(pred, gt)
            rec["grad_sim"][i] = gradient_similarity(pred, gt)
            p_np = pred[0].permute(1, 2, 0).cpu().numpy()
            rec["uiqm"][i] = uiqm(p_np)
            rec["uciqe"][i] = uciqe(p_np)
            if (i + 1) % 10 == 0 or i + 1 == N:
                print(f"  [{i+1}/{N}] {time.time()-t0:.0f}s", flush=True)

    summary = {"tag": "uieb_expert_fullmetrics", "n": N, "prefix": args.prefix,
               "seconds": round(time.time() - t0, 1),
               "metrics": {m: {"pooled": float(rec[m].mean())} for m in METRICS}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if args.npz:
        np.savez_compressed(args.npz, names=np.array(names),
                            **{m: rec[m] for m in METRICS})
    print("[expertrm] summary " + json.dumps(summary["metrics"]), flush=True)
    print(f"[expertrm] saved {args.out} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
