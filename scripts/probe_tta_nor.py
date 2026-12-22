"""P11: screen horizontal-flip TTA on the frozen NORES base (full test set).

For each full-image test pair:
  y0   = model(x)
  yh   = model(flip(x)) flipped back
  ytta = 0.5*(y0 + yh)
Reports PSNR / SSIM / LPIPS(alex) for y0 vs ytta, pooled and per group,
with paired stratified bootstrap.  Optional --x4 adds vflip and rot180.
No training; clean protocol check of how much inference-side headroom exists.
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
from probe_affine_ceiling import psnr_per_image  # noqa: E402
from test_crop_compare_full import calculate_psnr, calculate_ssim  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--npz", type=Path, default=None)
    ap.add_argument("--tag", default="nor_x2")
    ap.add_argument("--x4", action="store_true")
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
    print(f"[p11] model loaded n_param={n_param/1e6:.3f}M meta={ {k:meta.get(k) for k in ('epoch','finessm','finessm_res','finessm_nores')} }", flush=True)

    import lpips
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()

    root = args.data
    inp = root / "test" / "input"; tgt = root / "test" / "target"
    files = sorted(p.name for p in inp.iterdir() if p.is_file())
    names = []; groups = []
    keep = []
    for f in files:
        g, s, n = xbench.parse_name(f)
        if g in ("coral", "uieb", "euvp"):
            keep.append(f); names.append(f); groups.append(g)
    if args.limit:
        keep = keep[:args.limit]; names = names[:args.limit]; groups = groups[:args.limit]
    N = len(keep); groups = np.array(groups)
    print(f"[p11] test pairs={N}", flush=True)

    M = 4 if args.x4 else 2
    res = {k: {"psnr": np.zeros(N), "ssim": np.zeros(N), "lpips": np.zeros(N)} for k in ("base", "tta")}
    with torch.inference_mode():
        for i, fname in enumerate(keep):
            a_np, b_np = xbench.prepare(inp / fname, tgt / fname, "full", 256)
            h, w = a_np.shape[:2]
            a_p, b_p = xbench.pad_to(a_np), xbench.pad_to(b_np)
            x = xbench.to_tensor(a_p).unsqueeze(0).to(device)
            gt = xbench.to_tensor(b_p).unsqueeze(0).to(device)
            y0 = model(x).clamp(0, 1)
            acc = y0[:, :, :h, :w].float()
            if args.x4:
                yh = model(x.flip(-1)).clamp(0, 1).flip(-1)
                yv = model(x.flip(-2)).clamp(0, 1).flip(-2)
                yr = model(x.flip(-1).flip(-2)).clamp(0, 1).flip(-1).flip(-2)
                yt = (y0 + yh + yv + yr) / 4.0
            else:
                yh = model(x.flip(-1)).clamp(0, 1).flip(-1)
                yt = 0.5 * (y0 + yh)
            yt = yt[:, :, :h, :w].clamp(0, 1).float()
            gtc = gt[:, :, :h, :w].float()
            for key, pr in (("base", acc), ("tta", yt)):
                res[key]["psnr"][i] = calculate_psnr(pr, gtc)
                res[key]["ssim"][i] = calculate_ssim(pr, gtc)
                res[key]["lpips"][i] = float(lpips_fn(pr * 2 - 1, gtc * 2 - 1).item())
            if (i + 1) % 50 == 0 or i + 1 == N:
                el = time.time() - t0
                print(f"  [{i+1}/{N}] {el:.0f}s eta {el/(i+1)*(N-i-1):.0f}s", flush=True)

    def boot(base, new):
        d = new - base
        rng = np.random.default_rng(0); n = len(d); pooled = np.zeros(args.n_boot)
        for g in ("coral", "uieb", "euvp"):
            ii = np.where(groups == g)[0]
            if len(ii) == 0:
                continue
            dd = d[ii]
            pooled += dd[rng.integers(0, len(ii), size=(args.n_boot, len(ii)))].mean(1) * (len(ii) / n)
        lo, hi = np.percentile(pooled, [2.5, 97.5])
        p = 2 * min((pooled <= 0).mean(), (pooled >= 0).mean())
        return float(d.mean()), [float(lo), float(hi)], float(p)

    summary = {"tag": args.tag, "n": N, "x4": bool(args.x4), "ckpt": str(args.ckpt),
               "seconds": round(time.time() - t0, 1), "metrics": {}}
    for m in ("psnr", "ssim", "lpips"):
        b, t = res["base"][m], res["tta"][m]
        d, ci, p = boot(b, t)
        gd = {}
        for g in ("coral", "uieb", "euvp"):
            ii = groups == g
            gd[g] = {"n": int(ii.sum()), "base": float(b[ii].mean()), "tta": float(t[ii].mean()),
                     "delta": float((t[ii] - b[ii]).mean())}
        summary["metrics"][m] = {"pooled": {"base": float(b.mean()), "tta": float(t.mean()),
                                            "delta": d, "ci95": ci, "p": p},
                                 "groups": gd}
        print(f"[p11] {m:6s} base={b.mean():.4f} tta={t.mean():.4f} d={d:+.4f} "
              f"CI[{ci[0]:+.4f},{ci[1]:+.4f}] p={p:.4g} | "
              + " ".join(f"{g}={gd[g]['delta']:+.4f}" for g in gd), flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if args.npz:
        arrays = {"names": np.array(names), "groups": groups}
        for key in ("base", "tta"):
            for m in ("psnr", "ssim", "lpips"):
                arrays[f"{key}_{m}"] = res[key][m]
        np.savez_compressed(args.npz, **arrays)
    print(f"[p11] saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
