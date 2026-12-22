"""Full-protocol evaluation of our retrained FUSION on the 1352 test pairs."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parents[1] / "data" / "video131", HERE.parents[1] / "scripts"):
    if Path(_p).exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import xbench
from fusion_src import EnhancedCC_Module
from test_crop_compare_full import (
    calculate_psnr, calculate_ssim, edge_psnr, gradient_similarity, uiqm, uciqe,
)

METRICS = ["psnr", "ssim", "lpips", "edge_psnr", "grad_sim", "uiqm", "uciqe"]
GROUPS = ("coral", "uieb", "euvp")
GROUPS_W = {"coral": 74.0, "uieb": 89.0, "euvp": 1189.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--names-npz", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--npz", type=Path, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-full-metrics", action="store_true")
    ap.add_argument("--skip-lpips", action="store_true")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    model = EnhancedCC_Module().to(device)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    st = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    model.load_state_dict(st, strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    print("[fusion-eval] loaded %s params=%.3fM epoch=%s" % (
        args.ckpt, sum(p.numel() for p in model.parameters()) / 1e6,
        ck.get("epoch") if isinstance(ck, dict) else None), flush=True)

    z = np.load(args.names_npz, allow_pickle=True)
    names = [str(n) for n in z["names"]]
    grp = z["groups"].astype(str)
    N = len(names)
    if args.limit:
        N = min(args.limit, N)

    lpips_fn = None
    if not args.no_full_metrics and not args.skip_lpips:
        import lpips
        lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
    metrics = ["psnr", "ssim"]
    if not args.no_full_metrics:
        metrics = METRICS if lpips_fn is not None else [m for m in METRICS if m != "lpips"]
    rec = {m: np.zeros(N, dtype=np.float64) for m in metrics}
    print("[fusion-eval] evaluating %d pairs full metrics=%s" % (N, not args.no_full_metrics), flush=True)

    with torch.inference_mode():
        for i, fname in enumerate(names[:N]):
            a_np, b_np = xbench.prepare(args.data / "test/input" / fname,
                                        args.data / "test/target" / fname, "full", 256)
            h, w = a_np.shape[:2]
            x = xbench.to_tensor(xbench.pad_to(a_np)).unsqueeze(0).to(device)
            gt = xbench.to_tensor(xbench.pad_to(b_np)).unsqueeze(0).to(device)[:, :, :h, :w].float()
            out = model(x)
            pred = out[:, :, :h, :w].float().clamp(0.0, 1.0)
            rec["psnr"][i] = calculate_psnr(pred, gt)
            rec["ssim"][i] = calculate_ssim(pred, gt)
            if not args.no_full_metrics:
                if lpips_fn is not None:
                    rec["lpips"][i] = float(lpips_fn(pred * 2 - 1, gt * 2 - 1).item())
                rec["edge_psnr"][i] = edge_psnr(pred, gt)
                rec["grad_sim"][i] = gradient_similarity(pred, gt)
                p_np = pred[0].permute(1, 2, 0).cpu().numpy()
                rec["uiqm"][i] = uiqm(p_np)
                rec["uciqe"][i] = uciqe(p_np)
            if (i + 1) % 25 == 0 or i + 1 == N:
                el = time.time() - t0
                print("  [%d/%d] %.0fs eta %.0fs" % (i + 1, N, el, el / (i + 1) * (N - i - 1)), flush=True)
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    g = grp[:N]
    res = {"tag": "fusion_ours_full", "n": N, "seconds": round(time.time() - t0, 1), "metrics": {}}
    wsum = sum(GROUPS_W[gg] for gg in GROUPS if (g == gg).any())
    for m in metrics:
        arr = rec[m]
        groups = {gg: float(arr[g == gg].mean()) for gg in GROUPS if (g == gg).any()}
        weighted = float(sum(GROUPS_W[gg] * groups[gg] for gg in groups) / wsum)
        res["metrics"][m] = {"pooled": float(arr.mean()), "groups": groups, "official_weighted": weighted}
        print("[fusion-eval] %-9s pooled=%.5f weighted=%.5f groups=%s" % (
            m, arr.mean(), weighted, {k: round(v, 5) for k, v in groups.items()}), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    if args.npz:
        arrays = {"names": np.array(names[:N]), "groups": g}
        for m in metrics:
            arrays[m] = rec[m]
        np.savez_compressed(args.npz, **arrays)
    print("[fusion-eval] saved %s (%.0fs)" % (args.out, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
