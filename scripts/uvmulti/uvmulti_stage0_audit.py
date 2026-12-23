"""Stage-0 audit of the compact UVMulti temporal pack.

Reads manifest.csv under --root (split/video/sequence + sequence_enh), verifies
frame alignment, and reports:

- per video/split: frame count, resolution, raw->enh PSNR
- neighbor PSNR (raw and enhanced) at gaps 1, 2, 4, 8
- temporal residual smoothness: relative change of (enh - raw) between t and t+1
- single-frame predictability: ridge regression from raw-frame summary features
  to residual summary features (train videos -> val videos), R^2 per target

CPU only, numpy/PIL. No model training or GPU needed.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

GAPS = (1, 2, 4, 8)


def psnr_u8(a: np.ndarray, b: np.ndarray) -> float:
    d = a.astype(np.float32) - b.astype(np.float32)
    mse = float(np.mean(d * d)) / (255.0 ** 2)
    return float(10.0 * np.log10(1.0 / max(mse, 1e-12)))


def load_gray(path: Path, size: tuple[int, int] = (160, 90)) -> np.ndarray:
    im = Image.open(path).convert("L").resize(size, Image.BILINEAR)
    return np.asarray(im, dtype=np.float32) / 255.0


def raw_feats(img_u8: np.ndarray) -> np.ndarray:
    """Per-frame summary of the LQ image (16 dims)."""
    x = img_u8.astype(np.float32) / 255.0
    rgb = x.reshape(-1, 3)
    mean = rgb.mean(0)
    std = rgb.std(0)
    lum = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
    mx = rgb.max(1); mn = rgb.min(1)
    sat = (mx - mn) / np.maximum(mx, 1e-6)
    g = lum.reshape(img_u8.shape[0], img_u8.shape[1])
    gx = np.abs(np.diff(g, axis=1)).mean()
    gy = np.abs(np.diff(g, axis=0)).mean()
    p = np.percentile(lum, [1, 5, 25, 50, 75, 95, 99])
    return np.concatenate([mean, std, [lum.mean(), lum.std(), sat.mean(), gx + gy,
                                       float((lum > 0.98).mean()), float((lum < 0.02).mean())],
                           p.astype(np.float32)])


def residual_feats(raw_u8: np.ndarray, enh_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (full residual float32 HxWx3, residual summary 12 dims)."""
    a = raw_u8.astype(np.float32) / 255.0
    b = enh_u8.astype(np.float32) / 255.0
    d = b - a
    rgb_d = d.reshape(-1, 3)
    md = rgb_d.mean(0)
    sd = rgb_d.std(0)
    lum_d = 0.299 * d[:, :, 0] + 0.587 * d[:, :, 1] + 0.114 * d[:, :, 2]
    enh_lum = 0.299 * b[:, :, 0] + 0.587 * b[:, :, 1] + 0.114 * b[:, :, 2]
    raw_lum = 0.299 * a[:, :, 0] + 0.587 * a[:, :, 1] + 0.114 * a[:, :, 2]
    return d, np.concatenate([
        md, sd,
        [float(np.abs(d).mean()), float(lum_d.std()),
         float(enh_lum.mean() - raw_lum.mean()),
         float(enh_lum.std() - raw_lum.std()),
         float((b > 0.98).mean()), float((b < 0.02).mean())],
    ])


def ridge_r2(Xtr, Ytr, Xte, Yte, lam=1e-2):
    """Closed-form ridge per target column -> R^2 list."""
    mu = Xtr.mean(0); sd = Xtr.std(0) + 1e-6
    Ztr = (Xtr - mu) / sd
    Zte = (Xte - mu) / sd
    Ztr = np.concatenate([Ztr, np.ones((len(Ztr), 1))], 1)
    Zte = np.concatenate([Zte, np.ones((len(Zte), 1))], 1)
    W = np.linalg.solve(Ztr.T @ Ztr + lam * np.eye(Ztr.shape[1]), Ztr.T @ Ytr)
    pred = Zte @ W
    r2 = []
    for j in range(Ytr.shape[1]):
        ss_res = ((Yte[:, j] - pred[:, j]) ** 2).sum()
        ss_tot = ((Yte[:, j] - Yte[:, j].mean()) ** 2).sum() + 1e-12
        r2.append(float(1.0 - ss_res / ss_tot))
    return r2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-videos", type=int, default=0)
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.root / "manifest.csv", encoding="utf-8")))
    if args.max_videos:
        rows = rows[:args.max_videos]
    t0 = time.time()
    per_video = []
    Xraw_all, Yres_all = [], []
    for r in rows:
        sp, v = r["split"], r["video"]
        seq_dir = args.root / sp / v / "sequence"
        enh_dir = args.root / sp / v / "sequence_enh"
        fn = sorted(p.name for p in seq_dir.glob("*.jpg"))
        fe = sorted(p.name for p in enh_dir.glob("*.jpg"))
        assert fn == fe and len(fn) > 0, f"name mismatch in {sp}/{v}"
        n = len(fn)
        raw = np.stack([np.asarray(Image.open(seq_dir / f).convert("RGB"), dtype=np.uint8)
                        for f in fn])
        enh = np.stack([np.asarray(Image.open(enh_dir / f).convert("RGB"), dtype=np.uint8)
                        for f in fn])
        H, W = raw.shape[1:3]
        # raw -> enhanced PSNR
        pe = float(np.mean([psnr_u8(raw[i], enh[i]) for i in range(n)]))
        # neighbor PSNR at gaps
        gap_stats = {}
        for g in GAPS:
            if n <= g:
                continue
            pr = np.mean([psnr_u8(raw[i], raw[i + g]) for i in range(n - g)])
            pn = np.mean([psnr_u8(enh[i], enh[i + g]) for i in range(n - g)])
            gap_stats[str(g)] = {"raw_psnr": float(pr), "enh_psnr": float(pn)}
        # residual smoothness and summary feats
        rel_drift = []
        corr_prev = []
        xr, yr = [], []
        prev_d = None
        for i in range(n):
            d, y = residual_feats(raw[i], enh[i])
            xr.append(raw_feats(raw[i]))
            yr.append(y)
            if prev_d is not None:
                rel_drift.append(float(np.abs(d - prev_d).mean() / (np.abs(d).mean() + 1e-8)))
                a = d.ravel(); b = prev_d.ravel()
                den = (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)
                corr_prev.append(float(np.dot(a, b) / den))
            prev_d = d
        Xraw_all.append(np.array(xr, dtype=np.float32))
        Yres_all.append(np.array(yr, dtype=np.float32))
        ent = {"split": sp, "video": v, "frames": n, "h": H, "w": W,
               "enh_psnr": pe, "gaps": gap_stats,
               "residual_rel_drift": float(np.mean(rel_drift)) if rel_drift else None,
               "residual_cos_prev": float(np.mean(corr_prev)) if corr_prev else None}
        per_video.append(ent)
        print(f"[audit] {sp}/{v} n={n} {H}x{W} enh_psnr={pe:.2f} "
              f"g1raw={gap_stats.get('1',{}).get('raw_psnr',0):.2f} "
              f"g1enh={gap_stats.get('1',{}).get('enh_psnr',0):.2f} "
              f"drift={ent['residual_rel_drift']:.4f} ({time.time()-t0:.0f}s)", flush=True)

    X = np.concatenate(Xraw_all); Y = np.concatenate(Yres_all)
    # X rows do NOT carry split labels after concat; reconstruct from per_video frame counts
    split_of = np.concatenate([[pv["split"]] * pv["frames"] for pv in per_video])
    Xtr, Ytr = X[split_of == "train"], Y[split_of == "train"]
    Xva, Yva = X[split_of == "val"], Y[split_of == "val"]
    r2 = ridge_r2(Xtr, Ytr, Xva, Yva) if len(Xva) else []
    out = {"root": str(args.root), "n_videos": len(per_video),
           "n_frames": int(len(X)), "seconds": round(time.time() - t0, 1),
           "per_video": per_video,
           "residual_feature_names": ["dR", "dG", "dB", "dstdR", "dstdG", "dstdB",
                                      "abs_d_mean", "d_lum_std", "d_lum_mean",
                                      "d_lum_contrast", "enh_hi_frac", "enh_lo_frac"],
           "single_frame_predictability_r2_val": r2,
           "single_frame_predictability_r2_mean": float(np.mean(r2)) if r2 else None}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[audit] saved {args.out} ({time.time()-t0:.0f}s) mean_r2="
          f"{out['single_frame_predictability_r2_mean']}", flush=True)


if __name__ == "__main__":
    main()
