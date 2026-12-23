#!/usr/bin/env python3
"""Stage 2A: single-frame student distillation probe on UVMulti.

Uses the Stage-1B aligned cache (center y0/raw + flow-warped neighbor raw).
Pipeline for teacher seed 42:
  1. Train a 3-frame spatial teacher (`nbr`: y0 + raw + warped prev/next raw
     + consistency masks) with the Stage-1B recipe (base24, 32 ep, seed 42)
     and save its checkpoint.
  2. Train single-frame students (same SpatialHead, neighbor channels zeroed):
       center  : L = L1(pred, GT)
       kd_w    : L = L1(pred, GT) + w * L1(pred, detach(teacher_pred))
     for w in {0.5, 1.0}. Same seed/crop stream as center so the comparison is
     paired.
Question: can a single-frame student absorb any of the teacher's +0.40 dB
temporal gain without seeing neighbor frames? If not, EUVP/UIEB transfer from
this temporal teacher is unlikely.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_uvmulti_temporal_spatial import (  # noqa: E402
    SpatialHead, DataPack, build_aligned_cache, make_triplets, psnr_array, eval_split,
)


def train_loop(args, pack: DataPack, arm: str, seed: int, device,
               teacher=None, kd_w: float = 0.0, log_prefix="[s2a] "):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    model = SpatialHead(in_ch=14, base=args.base).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=args.min_lr)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp and device.type == "cuda")
    tr = pack.split_indices["train"]
    hist = []
    best = (-1e9, 1, None)
    t0 = time.time()
    if teacher is not None:
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = rng.permutation(tr)
        nb = len(perm) // args.batch
        if args.steps_limit and nb > args.steps_limit:
            nb = args.steps_limit
        tot = 0.0
        nseen = 0
        for bi in range(nb):
            sel = perm[bi * args.batch:(bi + 1) * args.batch]
            # same crops for teacher (neighbors available) and student (neighbors zeroed)
            xb, yb, y0b = pack.make_batch_train(sel, "nbr", rng, args.crop)
            xt_student = xb.copy()
            xt_student[:, 6:14] = 0.0
            # teacher sees the neighbor-aware input; students see center-only
            xt = torch.from_numpy(xb if arm == "teacher" else xt_student).to(device, non_blocking=True)
            yt = torch.from_numpy(yb).to(device, non_blocking=True)
            y0t = torch.from_numpy(y0b).to(device, non_blocking=True)
            tpred = None
            if teacher is not None and kd_w > 0:
                with torch.no_grad():
                    xt_nbr = torch.from_numpy(xb).to(device, non_blocking=True)
                    tout = teacher(xt_nbr)
                    tpred = (y0t + tout).clamp(0.0, 1.0)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=args.amp and device.type == "cuda"):
                out = model(xt)
                pred = (y0t + out).clamp(0.0, 1.0)
                loss = F.l1_loss(pred, yt)
                if tpred is not None:
                    loss = loss + kd_w * F.l1_loss(pred, tpred)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
            tot += float(loss.item()) * len(sel)
            nseen += len(sel)
        sched.step()
        if ep % args.eval_every == 0 or ep == args.epochs:
            eval_arm = "nbr" if arm == "teacher" else "center"
            pv = eval_split(model, pack, "val", eval_arm, device, batch=args.eval_batch)
            vm = float(pv.mean())
            hist.append({"epoch": ep, "train_loss": tot / max(nseen, 1), "val_psnr": vm})
            print(f"{log_prefix}[{arm} kd={kd_w} s{seed}] ep{ep}/{args.epochs} "
                  f"loss={tot/max(nseen,1):.5f} val={vm:.4f}", flush=True)
            if vm > best[0]:
                best = (vm, ep, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        else:
            print(f"{log_prefix}[{arm} kd={kd_w} s{seed}] ep{ep}/{args.epochs} "
                  f"loss={tot/max(nseen,1):.5f}", flush=True)
    model.load_state_dict(best[2])
    pt = eval_split(model, pack, "test", "nbr" if arm == "teacher" else "center",
                    device, batch=args.eval_batch)
    print(f"{log_prefix}[{arm} kd={kd_w} s{seed}] DONE best_ep={best[1]} "
          f"val={best[0]:.4f} test={pt.mean():.4f} total_s={time.time()-t0:.0f}", flush=True)
    run = {"arm": arm, "kd_w": kd_w, "seed": seed, "best_epoch": best[1],
           "val_psnr": best[0], "test_psnr": float(pt.mean()), "hist": hist}
    return run, pt, best[2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("/project/liuziang/datasets/UVMulti_stage0"))
    ap.add_argument("--stage1a-cache", type=Path,
                    default=Path("/project/liuziang/ARC-Depth/phys_head/results_E/uvmulti_stage1a/cache"))
    ap.add_argument("--out", type=Path,
                    default=Path("/project/liuziang/ARC-Depth/phys_head/results_E/uvmulti_stage2a"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--kd-w", default="0.5,1.0")
    ap.add_argument("--epochs", type=int, default=32)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--base", type=int, default=24)
    ap.add_argument("--amp", type=int, default=1)
    ap.add_argument("--eval-every", type=int, default=8)
    ap.add_argument("--eval-batch", type=int, default=2)
    ap.add_argument("--steps-limit", type=int, default=0)
    ap.add_argument("--limit-per-split", type=int, default=0)
    ap.add_argument("--cache-workers", type=int, default=8)
    ap.add_argument("--rebuild-cache", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tag", default="uvmulti_stage2a")
    args = ap.parse_args()

    torch.set_num_threads(min(8, os.cpu_count() or 8))
    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)
    cache_dir = args.out / "aligned"
    if args.limit_per_split == 0 and not cache_dir.exists():
        cache_dir.symlink_to(args.out.parent / "uvmulti_stage1b" / "aligned")

    meta1a = json.loads((args.stage1a_cache / "cache_meta.json").read_text())
    frames_meta = meta1a["frames"]
    triplets = make_triplets(frames_meta, args.limit_per_split)
    ameta = build_aligned_cache(args, triplets, frames_meta, cache_dir)
    args.h, args.w = ameta["h"], ameta["w"]
    # only center + nbr arrays needed (no GT-neighbor oracle)
    args.heads = "center,nbr"
    pack = DataPack(args, triplets, cache_dir)
    te = pack.split_indices["test"]
    base_psnr = np.zeros(len(te), dtype=np.float64)
    for k, i in enumerate(te):
        base_psnr[k] = psnr_array((pack.y0[i][None].astype(np.float32) / 255.0),
                                  (pack.gt[i][None].astype(np.float32) / 255.0))[0]
    print(f"[s2a] base y0 test PSNR {base_psnr.mean():.4f}", flush=True)

    results = {"tag": args.tag,
               "config": {"seed": args.seed, "epochs": args.epochs, "batch": args.batch,
                          "crop": args.crop, "lr": args.lr, "base": args.base,
                          "kd_w": args.kd_w},
               "n": {sp: int(len(pack.split_indices[sp])) for sp in ["train", "val", "test"]},
               "base_test": {"psnr": float(base_psnr.mean()),
                             "by_video": {str(v): float(base_psnr[pack.video[te] == v].mean())
                                          for v in sorted(set(pack.video[te]))}},
               "runs": {}}
    arrays = {"base_test": base_psnr.astype(np.float32),
              "test_video": np.array([str(v) for v in pack.video[te]]),
              "test_t": np.array([t["t"] for t in triplets if t["split"] == "test"])}
    out_json = args.out / "stage2a_distill.json"
    out_npz = args.out / "stage2a_per_frame.npz"
    ckpt_dir = args.out / "ckpt"
    ckpt_dir.mkdir(exist_ok=True)

    # 1) teacher nbr
    run, pt, state = train_loop(args, pack, "teacher", args.seed, device, teacher=None, kd_w=0.0)
    arrays[f"teacher_s{args.seed}_test_psnr"] = pt.astype(np.float32)
    results["runs"]["teacher"] = run
    torch.save({"state_dict": state, "head": "nbr", "seed": args.seed,
                "best_epoch": run["best_epoch"], "val_psnr": run["val_psnr"],
                "test_psnr": run["test_psnr"]}, ckpt_dir / f"teacher_nbr_s{args.seed}.pt")
    teacher = SpatialHead(in_ch=14, base=args.base).to(device)
    teacher.load_state_dict(state)
    teacher.eval()
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    np.savez_compressed(out_npz, **arrays)

    # 2) single-frame baseline and KD students (same seed/crop stream per run)
    center_pt = None
    for w in [0.0] + [float(x) for x in args.kd_w.split(",") if x.strip()]:
        name = "center" if w == 0.0 else f"kd{w:g}"
        run, pt, st = train_loop(args, pack, name, args.seed, device,
                                 teacher=(teacher if w > 0 else None), kd_w=w)
        arrays[f"{name}_s{args.seed}_test_psnr"] = pt.astype(np.float32)
        results["runs"][name] = run
        torch.save({"state_dict": st, "head": name, "seed": args.seed,
                    "kd_w": w, "best_epoch": run["best_epoch"],
                    "val_psnr": run["val_psnr"], "test_psnr": run["test_psnr"]},
                   ckpt_dir / f"{name}_s{args.seed}.pt")
        if w == 0.0:
            center_pt = pt
        out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        np.savez_compressed(out_npz, **arrays)

    # comparisons
    rng = np.random.default_rng(42)

    def boot_ci(d, nboot=20000):
        bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(nboot)])
        return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]

    comp = {}
    t_arr = arrays[f"teacher_s{args.seed}_test_psnr"].astype(np.float64)
    for name in ["teacher"] + (["center"] if center_pt is not None else []) + \
                [f"kd{float(x):g}" for x in args.kd_w.split(",") if x.strip()]:
        a = arrays[f"{name}_s{args.seed}_test_psnr"].astype(np.float64)
        ent = {"test_mean": float(a.mean()), "delta_base": float(a.mean() - base_psnr.mean()),
               "delta_vs_center": float(a.mean() - center_pt.mean()),
               "ci95_vs_center": boot_ci(a - center_pt),
               "by_video": {str(v): float(a[pack.video[te] == v].mean() - center_pt[pack.video[te] == v].mean())
                            for v in sorted(set(pack.video[te]))}}
        comp[name] = ent
    results["comparisons_vs_center"] = comp
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("[s2a] comparisons vs center:", json.dumps(
        {k: {"test_mean": round(v["test_mean"], 4), "delta_vs_center": round(v["delta_vs_center"], 4),
             "ci": [round(v["ci95_vs_center"][0], 4), round(v["ci95_vs_center"][1], 4)]}
         for k, v in comp.items()}, indent=1), flush=True)
    print(f"[s2a] ALL DONE saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
