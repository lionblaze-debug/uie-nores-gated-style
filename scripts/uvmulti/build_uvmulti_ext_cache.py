#!/usr/bin/env python3
"""Build Stage-1A cache for the 30-video UVMulti extension (reuse old 14 videos).

Reads data root manifest.csv (now 22 videos: 16 train / 3 val / 3 test),
copies y0/gt uint8 rows for the original 14 videos from the old cache, and
runs frozen NORES forward (features_and_y0) only for the 8 new train videos.
Writes a full cache_meta.json with the frame list expected by
probe_uvmulti_temporal_spatial.py.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import xbench
from probe_gated_style import features_and_y0


def load_tensor(path: Path) -> torch.Tensor:
    a = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(a.transpose(2, 0, 1).copy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("/project/liuziang/datasets/UVMulti_stage0"))
    ap.add_argument("--old-cache", type=Path,
                    default=Path("/project/liuziang/ARC-Depth/phys_head/results_E/uvmulti_stage1a/cache"))
    ap.add_argument("--out", type=Path,
                    default=Path("/project/liuziang/ARC-Depth/phys_head/results_E/uvmulti_ext/stage1a_cache"))
    ap.add_argument("--ckpt", type=Path, default=Path("runs/F_nores/best.pt"))
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)

    rows = list(csv.DictReader(open(args.data / "manifest.csv", encoding="utf-8")))
    frames = []
    for r in rows:
        sp, v = r["split"], r["video"]
        seq = sorted(p.name for p in (args.data / sp / v / "sequence").glob("*.jpg"))
        enh = sorted(p.name for p in (args.data / sp / v / "sequence_enh").glob("*.jpg"))
        assert seq == enh and len(seq) == 160, (sp, v, len(seq), len(enh))
        for t, fn in enumerate(seq):
            frames.append({"split": sp, "video": v, "t": t,
                           "raw": f"{sp}/{v}/sequence/{fn}",
                           "gt": f"{sp}/{v}/sequence_enh/{fn}"})
    N = len(frames)
    meta_p = args.out / "cache_meta.json"
    y0_p, gt_p = args.out / "y0_u8.npy", args.out / "gt_u8.npy"
    if meta_p.exists() and y0_p.exists() and gt_p.exists():
        m = json.loads(meta_p.read_text())
        if m.get("n") == N and m.get("complete"):
            print(f"[extcache] already complete n={N}", flush=True)
            return

    old_meta = json.loads((args.old_cache / "cache_meta.json").read_text())
    old_frames = old_meta["frames"]
    old_map = {(f["split"], f["video"], f["raw"].split("/")[-1]): i for i, f in enumerate(old_frames)}
    old_y0 = np.load(args.old_cache / "y0_u8.npy", mmap_mode="r")
    old_gt = np.load(args.old_cache / "gt_u8.npy", mmap_mode="r")
    H, W = old_y0.shape[2], old_y0.shape[3]
    print(f"[extcache] n={N} old={len(old_frames)} {H}x{W}", flush=True)

    y0_mm = np.lib.format.open_memmap(y0_p, mode="w+", dtype=np.uint8, shape=(N, 3, H, W))
    gt_mm = np.lib.format.open_memmap(gt_p, mode="w+", dtype=np.uint8, shape=(N, 3, H, W))

    todo = []
    n_copy = 0
    for i, f in enumerate(frames):
        key = (f["split"], f["video"], f["raw"].split("/")[-1])
        oi = old_map.get(key)
        if oi is not None:
            y0_mm[i] = old_y0[oi]
            gt_mm[i] = old_gt[oi]
            n_copy += 1
        else:
            todo.append(i)
    print(f"[extcache] copied {n_copy}, need compute {len(todo)}", flush=True)

    if todo:
        model, _, _, nparam, _ = xbench.load_model(args.ckpt, device)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        t0 = time.time()
        for s in range(0, len(todo), args.batch):
            sel = todo[s:s + args.batch]
            xr = torch.stack([load_tensor(args.data / frames[i]["raw"]) for i in sel]).to(device)
            with torch.inference_mode():
                _, y0 = features_and_y0(model, xr)
                y0c = y0.float().clamp(0.0, 1.0)
            y0u8 = (y0c * 255.0).round().to(torch.uint8).cpu().numpy()
            gtu8 = (xr.float() * 255.0).round().to(torch.uint8).cpu().numpy()
            for j, i in enumerate(sel):
                y0_mm[i] = y0u8[j]
                gt_mm[i] = gtu8[j]
            done = min(s + args.batch, len(todo))
            if done % 200 < args.batch or done == len(todo):
                el = time.time() - t0
                print(f"  [extcache] {done}/{len(todo)} {el:.0f}s ({el/max(done,1):.2f}s/img)", flush=True)
    y0_mm.flush(); gt_mm.flush()
    meta = {"n": N, "h": H, "w": W, "complete": True, "frames": frames,
            "n_new_computed": len(todo), "n_reused": n_copy}
    meta_p.write_text(json.dumps(meta), encoding="utf-8")
    print(f"[extcache] done n={N} reused={n_copy} computed={len(todo)}", flush=True)


if __name__ == "__main__":
    main()
