"""Retrain FUSION (0.28M, CVPRW 2025) on our own 10,814 train pairs.

Same recipe as NORES: crop 256, batch 48, AdamW lr 2e-4 wd 1e-4,
L1 + 0.1*grad + 0.05*perceptual, video=5 weighted sampling, AMP.
Only the architecture is swapped (FUSION from scratch, no warm start).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parents[1] / "data" / "video131", HERE.parents[1] / "scripts"):
    if Path(_p).exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import train_rgb_v7 as v7
import train_enh_gpu as teg
from dataset_enhance import EnhancePairs
from fusion_src import EnhancedCC_Module


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--crop-size", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--log-every", type=int, default=40)
    ap.add_argument("--perceptual", action="store_true")
    ap.add_argument("--perc-weight", type=float, default=0.05)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--source-weight", default="video=5")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    v7.set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        print("[fusion] %s %.1f GB | torch %s amp=%s" % (
            torch.cuda.get_device_name(0),
            torch.cuda.get_device_properties(0).total_memory / 2**30, torch.__version__, args.amp), flush=True)

    train_ds = EnhancePairs(args.data, "train", crop=args.crop_size, augment=True)
    val_ds = teg.EvalPairs(args.data, "val", size=args.crop_size)
    print("[data] train pairs=%d val pairs=%d" % (len(train_ds), len(val_ds)), flush=True)

    dp = device.type == "cuda"
    sampler = None
    if args.source_weight:
        wmap = {}
        for item in args.source_weight.split(","):
            k, v = item.split("=")
            wmap[k.strip()] = float(v)
        srcs = [n.split("__", 1)[0] for n in train_ds.names]
        counts = Counter(srcs)
        w = torch.tensor([wmap.get(s, 1.0) for s in srcs], dtype=torch.double)
        sampler = WeightedRandomSampler(w, num_samples=len(w), replacement=True)
        eff = {s: counts[s] * wmap.get(s, 1.0) for s in counts}
        tot = sum(eff.values())
        print("[sample] effective " + " ".join("%s:%.1f%%" % (s, eff[s] / tot * 100) for s in sorted(counts)), flush=True)

    mp_ctx = "spawn" if args.workers > 0 else None
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=sampler is None, sampler=sampler,
                              num_workers=args.workers, drop_last=True, pin_memory=dp,
                              multiprocessing_context=mp_ctx, persistent_workers=args.workers > 0,
                              prefetch_factor=4 if args.workers > 0 else None)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=max(1, args.workers // 2), drop_last=False, pin_memory=dp,
                            multiprocessing_context=mp_ctx, persistent_workers=args.workers > 0)

    model = EnhancedCC_Module().to(device)
    n_params = sum(q.numel() for q in model.parameters())
    print("[fusion] params=%d (%.3f M)" % (n_params, n_params / 1e6), flush=True)
    perceptual = v7.PerceptualLoss(device).to(device) if args.perceptual else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5, min_lr=1e-6)

    args.out.mkdir(parents=True, exist_ok=True)
    start_epoch, best_val = 1, float("inf")
    if args.resume and (args.out / "last.pt").exists():
        ck = torch.load(args.out / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        start_epoch = ck["epoch"] + 1
        best_val = float(ck.get("val_loss", float("inf")))
        print("[resume] from epoch %d val=%.5f" % (ck["epoch"], best_val), flush=True)

    cfg = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    cfg.update(n_params=n_params, device=str(device), arch="FUSION-CVPRW25")
    (args.out / "run_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    if args.max_steps:
        model.train()
        it = iter(train_loader)
        t0 = time.time()
        for step in range(args.max_steps):
            rgb, tgt = next(it)
            rgb, tgt = rgb.to(device), tgt.to(device)
            with torch.cuda.amp.autocast(enabled=args.amp and device.type == "cuda"):
                out = model(rgb)
                loss = torch.nn.functional.l1_loss(out, tgt) + 0.1 * v7.gradient_loss(out, tgt)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        dt = time.time() - t0
        print("[bench] %d steps in %.1fs -> %.3f s/step, %.2f min/epoch" % (
            args.max_steps, dt, dt / args.max_steps, dt / args.max_steps * (len(train_ds) / args.batch_size) / 60), flush=True)
        return

    t_start = time.time()
    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        train_loss = v7.run_epoch(model, teg.progress(train_loader, args.log_every, "[ep%d] train " % epoch),
                                  optimizer, device, perceptual=perceptual,
                                  perceptual_weight=args.perc_weight, use_amp=args.amp)
        val_loss = v7.run_epoch(model, teg.progress(val_loader, 0), None, device, perceptual=None)
        lr_now = optimizer.param_groups[0]["lr"]
        dt = time.time() - t0
        print("Epoch %03d/%d train=%.5f val=%.5f lr=%.2e %.1fmin ETA %.0fmin" % (
            epoch, args.epochs, train_loss, val_loss, lr_now, dt / 60,
            dt * (args.epochs - epoch) / 60), flush=True)
        state = {"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(), "train_loss": train_loss, "val_loss": val_loss}
        torch.save(state, args.out / "last.pt")
        if val_loss < best_val:
            best_val = val_loss
            torch.save(state, args.out / "best.pt")
            print("        new best -> " + str(args.out / "best.pt"), flush=True)
        scheduler.step(val_loss)
    print("Done in %.1f min. best val=%.5f" % ((time.time() - t_start) / 60.0, best_val), flush=True)


if __name__ == "__main__":
    main()
