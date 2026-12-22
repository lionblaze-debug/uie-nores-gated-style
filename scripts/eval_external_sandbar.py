"""Stage 0: evaluate an external checkpoint (SandBAR) on our 1352 full-image protocol.

Protocol matches our internal benchmark (xbench.prepare full; target resized to
input size with PIL bicubic if needed; RGB float32 /255):
  - zero training, only inference
  - SandBAR official inference: right/bottom reflection pad to multiple of 16,
    take the full-resolution head output (tuple index 2), crop to original size,
    clamp to [0,1]
  - metrics on the original-size float prediction vs target:
    PSNR, SSIM (our definitions), plus optional full suite (LPIPS, Edge-PSNR,
    GradSim, UIQM, UCIQE)
  - per-group means and official-domain-weighted mean (74/89/1189)
"""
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
    if str(_p) not in sys.path and Path(_p).exists():
        sys.path.insert(0, str(_p))

import xbench  # noqa: E402
from test_crop_compare_full import (  # noqa: E402
    calculate_psnr, calculate_ssim, edge_psnr, gradient_similarity, uiqm, uciqe,
)

GROUPS = ("coral", "uieb", "euvp")
GROUPS_W = {"coral": 74.0, "uieb": 89.0, "euvp": 1189.0}
METRICS = ["psnr", "ssim", "lpips", "edge_psnr", "grad_sim", "uiqm", "uciqe"]


def load_sandbar(root: Path, ckpt: Path, device):
    sys.path.insert(0, str(root))
    from sandbar_code.models.sandbar import build_net
    model = build_net()
    ck = torch.load(ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(ck["model"], strict=True)
    return model.to(device).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sandbar-root", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--names-npz", type=Path, required=True,
                    help="npz with names/groups order (d6_nores.npz)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--npz", type=Path, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--crop", type=int, default=0,
                    help="if >0 evaluate central crop of this size instead of full")
    ap.add_argument("--no-full-metrics", action="store_true")
    ap.add_argument("--skip-lpips", action="store_true")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    model = load_sandbar(args.sandbar_root, args.ckpt, device)
    print(f"[sbar] loaded SandBAR {sum(p.numel() for p in model.parameters())/1e6:.3f}M "
          f"on {device} ({time.time()-t0:.0f}s)", flush=True)

    z = np.load(args.names_npz, allow_pickle=True)
    names = [str(n) for n in z["names"]]
    grp = z["groups"].astype(str)
    N = len(names) if not args.limit else min(args.limit, len(names))
    print(f"[sbar] evaluating {N} pairs crop={args.crop} full_metrics={not args.no_full_metrics}",
          flush=True)

    lpips_fn = None
    if not args.no_full_metrics and not args.skip_lpips:
        import lpips
        lpips_fn = lpips.LPIPS(net="alex").to(device).eval()

    metrics = ["psnr", "ssim"]
    if not args.no_full_metrics:
        metrics = METRICS if lpips_fn is not None else [m for m in METRICS if m != "lpips"]
    rec = {m: np.zeros(N, dtype=np.float64) for m in metrics}
    with torch.inference_mode():
        for i, fname in enumerate(names[:N]):
            a_np, b_np = xbench.prepare(args.data / "test/input" / fname,
                                        args.data / "test/target" / fname,
                                        "crop" if args.crop else "full", args.crop or 256)
            h, w = a_np.shape[:2]
            x = xbench.to_tensor(a_np).unsqueeze(0).to(device)
            gt = xbench.to_tensor(b_np).unsqueeze(0).to(device).float()
            xp = F.pad(x, (0, (-w) % 16, 0, (-h) % 16), "reflect")
            out = model(xp)
            pred = out[2][..., :h, :w].float().clamp(0.0, 1.0)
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
                print(f"  [{i+1}/{N}] {el:.0f}s eta {el/(i+1)*(N-i-1):.0f}s", flush=True)
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    g = grp[:N]
    res = {"tag": "stage0_sandbar", "n": N, "crop": args.crop,
           "seconds": round(time.time() - t0, 1), "metrics": {}}
    wsum = sum(GROUPS_W[gg] for gg in GROUPS if (g == gg).any())
    for m in metrics:
        arr = rec[m]
        groups = {gg: float(arr[g == gg].mean()) for gg in GROUPS if (g == gg).any()}
        weighted = float(sum(GROUPS_W[gg] * groups[gg] for gg in groups) / wsum)
        res["metrics"][m] = {"pooled": float(arr.mean()), "groups": groups,
                             "official_weighted": weighted}
        print(f"[sbar] {m:9s} pooled={arr.mean():.5f} weighted={weighted:.5f} "
              f"groups={ {k: round(v, 5) for k, v in groups.items()} }", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    if args.npz:
        arrays = {"names": np.array(names[:N]), "groups": g}
        for m in metrics:
            arrays[m] = rec[m]
        np.savez_compressed(args.npz, **arrays)
        print(f"[sbar] saved {args.npz}", flush=True)
    print(f"[sbar] saved {args.out} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
