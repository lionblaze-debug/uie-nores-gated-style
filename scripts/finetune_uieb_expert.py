"""UIEB-specialist fine-tune from the NORES (FineSSMLite) checkpoint.

Motivation: our training mix samples UIEB at only 5.4% (712/10,814 pairs;
video=5 upweights coral to 22.3%, EUVP 72.3%), while the same-capacity
Semi-UIR (CVPR 2023) control trains on a 50% UIEB labeled batch and scores
24.60 on our UIEB calibration set vs our 21.12 (P14). The frozen-head oracle is
only +0.06 dB overall, so this experiment fine-tunes the whole backbone on
UIEB train pairs only and selects the best epoch by full-image PSNR on the
UIEB validation pairs (89 pairs, same protocol as test: full-res, pad /16
edge, clamp [0,1]).

Recipe kept equal to the NORES fine-tuning setup: crop 256, flip/rot90
augmentation, L1 + 0.1*grad + 0.05*perceptual, AdamW, AMP. Only the data
distribution (UIEB-only) and a smaller lr with cosine decay differ.

Saves checkpoints fully compatible with `xbench.load_model`.  Optionally
evaluates the best checkpoint on the full 1,352 test pairs (PSNR/SSIM).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parents[1] / "data" / "video131", HERE.parents[1] / "scripts",
           HERE.parent / "experiments" / "scripts"):
    if str(_p) not in sys.path and Path(_p).exists():
        sys.path.insert(0, str(_p))

import xbench  # noqa: E402
import train_rgb_v7 as v7  # noqa: E402
from dataset_enhance import EnhancePairs  # noqa: E402
from test_crop_compare_full import calculate_psnr, calculate_ssim  # noqa: E402

GROUPS = ("coral", "uieb", "euvp")


def group_of(name: str) -> str:
    return name.split("__", 1)[0]


def eval_split_psnr_ssim(model, data: Path, split: str, device, names=None,
                         max_images: int = 0, log_every: int = 50):
    """Full-image protocol eval (xbench.prepare + pad_to 16 edge + clamp)."""
    inp_dir = data / split / "input"
    tgt_dir = data / split / "target"
    if names is None:
        names = sorted(p.name for p in inp_dir.iterdir() if p.is_file())
    if max_images:
        names = names[:max_images]
    rec = {k: [] for k in ("psnr", "ssim")}
    groups = []
    model.eval()
    t0 = time.time()
    with torch.inference_mode():
        for i, fname in enumerate(names):
            a_np, b_np = xbench.prepare(inp_dir / fname, tgt_dir / fname, "full", 256)
            h, w = a_np.shape[:2]
            x = xbench.to_tensor(xbench.pad_to(a_np, 16)).unsqueeze(0).to(device)
            gt = xbench.to_tensor(b_np).unsqueeze(0).to(device).float()
            pred = model(x)[:, :, :h, :w].float().clamp(0.0, 1.0)
            rec["psnr"].append(float(calculate_psnr(pred, gt)))
            rec["ssim"].append(float(calculate_ssim(pred, gt)))
            groups.append(group_of(fname))
            if (i + 1) % log_every == 0 or i + 1 == len(names):
                el = time.time() - t0
                print(f"    [eval {split}] {i+1}/{len(names)} {el:.0f}s "
                      f"({el/(i+1):.2f}s/img)", flush=True)
    g = np.array(groups)
    out = {"n": len(names), "names": names, "groups": g.tolist(),
           "psnr": np.array(rec["psnr"]), "ssim": np.array(rec["ssim"]),
           "psnr_groups": {}, "ssim_groups": {}}
    for gg in GROUPS:
        sel = g == gg
        if sel.any():
            out["psnr_groups"][gg] = float(out["psnr"][sel].mean())
            out["ssim_groups"][gg] = float(out["ssim"][sel].mean())
    out["psnr_pooled"] = float(out["psnr"].mean())
    out["ssim_pooled"] = float(out["ssim"].mean())
    return out


def eval_center_crop_psnr(model, data: Path, split: str, device, names,
                          size: int = 256) -> float:
    """Cheap per-epoch selection metric: 256x256 centre crop PSNR (P12 style)."""
    inp_dir = data / split / "input"
    tgt_dir = data / split / "target"
    model.eval()
    vals = []
    with torch.inference_mode():
        for fname in names:
            im = Image.open(inp_dir / fname).convert("RGB")
            w, h = im.size
            s = size / min(w, h)
            nw, nh = max(size, int(round(w * s))), max(size, int(round(h * s)))
            if (nw, nh) != (w, h):
                im = im.resize((nw, nh), Image.BICUBIC)
            w, h = im.size
            left, top = (w - size) // 2, (h - size) // 2
            a = np.asarray(im.crop((left, top, left + size, top + size)), dtype=np.float32) / 255.0
            t = Image.open(tgt_dir / fname).convert("RGB")
            w, h = t.size
            s = size / min(w, h)
            nw, nh = max(size, int(round(w * s))), max(size, int(round(h * s)))
            if (nw, nh) != (w, h):
                t = t.resize((nw, nh), Image.BICUBIC)
            w, h = t.size
            left, top = (w - size) // 2, (h - size) // 2
            b = np.asarray(t.crop((left, top, left + size, top + size)), dtype=np.float32) / 255.0
            x = xbench.to_tensor(a).unsqueeze(0).to(device)
            gt = xbench.to_tensor(b).unsqueeze(0).to(device)
            vals.append(float(calculate_psnr(model(x).float().clamp(0.0, 1.0), gt)))
    return float(np.mean(vals))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--min-lr", type=float, default=5e-6)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--source", default="uieb")
    ap.add_argument("--grad-w", type=float, default=0.1)
    ap.add_argument("--perc-w", type=float, default=0.05)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--max-steps", type=int, default=0, help="smoke cap train steps/epoch")
    ap.add_argument("--val-limit", type=int, default=0, help="smoke cap val UIEB images")
    ap.add_argument("--eval-test", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    v7.set_seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    model, meta, kwargs, n_param, _ = xbench.load_model(args.ckpt, device)
    model.train()
    for p in model.parameters():
        p.requires_grad_(True)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[uiebe] loaded {args.ckpt} params={n_param/1e6:.3f}M trainable={n_train/1e6:.3f}M "
          f"epoch={meta.get('epoch')} val={meta.get('val_loss')}", flush=True)

    train_ds = EnhancePairs(args.data, "train", crop=args.crop, augment=True,
                            source=args.source)
    print(f"[uiebe] train pairs ({args.source}) = {len(train_ds)}", flush=True)
    if len(train_ds) == 0:
        raise SystemExit("no training pairs for requested source")

    # validation UIEB full-image list
    val_names = sorted(p.name for p in (args.data / "val" / "input").iterdir()
                       if p.is_file() and group_of(p.name) == args.source)
    if args.val_limit:
        val_names = val_names[:args.val_limit]
    print(f"[uiebe] val {args.source} pairs = {len(val_names)}", flush=True)

    loader_kw = dict(num_workers=args.workers, pin_memory=device.type == "cuda",
                     drop_last=True, persistent_workers=args.workers > 0,
                     prefetch_factor=4 if args.workers > 0 else None)
    if args.workers > 0:
        loader_kw["multiprocessing_context"] = "spawn"
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, **loader_kw)
    print(f"[uiebe] steps/epoch = {len(train_loader)}", flush=True)

    perceptual = None
    if args.perc_w > 0:
        perceptual = v7.PerceptualLoss(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1),
                                                       eta_min=args.min_lr)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=(not args.no_amp) and device.type == "cuda")
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=(not args.no_amp) and device.type == "cuda")
    amp_on = (not args.no_amp) and device.type == "cuda"

    orig_ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)

    # step-0 baseline on val (cheap centre-crop selection metric; full-res at the end)
    base_crop = eval_center_crop_psnr(model, args.data, "val", device, val_names, size=args.crop)
    print(f"[uiebe] step0 val {args.source} centre-crop256 PSNR={base_crop:.4f}", flush=True)

    best_val = -1e9
    best_ep = 0
    hist = []
    for ep in range(1, args.epochs + 1):
        model.train()
        tot, cnt, nstep = 0.0, 0, 0
        te = time.time()
        for step, (rgb, tgt) in enumerate(train_loader):
            rgb = rgb.to(device, non_blocking=True)
            tgt = tgt.to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=amp_on):
                pred = model(rgb)
                loss = F.l1_loss(pred, tgt) + args.grad_w * v7.gradient_loss(pred, tgt)
                if perceptual is not None:
                    loss = loss + args.perc_w * perceptual(pred, tgt)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += float(loss.item()) * rgb.size(0)
            cnt += rgb.size(0)
            nstep += 1
            if args.max_steps and nstep >= args.max_steps:
                break
        train_loss = tot / max(cnt, 1)
        sched.step()
        lr_now = opt.param_groups[0]["lr"]
        t_train = time.time() - te
        val_psnr = eval_center_crop_psnr(model, args.data, "val", device, val_names, size=args.crop)
        hist.append({"epoch": ep, "train_loss": train_loss, "val_crop256_psnr": val_psnr,
                     "lr": lr_now, "sec_train": round(t_train, 1)})
        print(f"[uiebe] ep {ep}/{args.epochs} train={train_loss:.5f} "
              f"val_{args.source}_crop256_psnr={val_psnr:.4f} "
              f"lr={lr_now:.2e} train_s={t_train:.0f} total_s={time.time()-t0:.0f}", flush=True)
        if val_psnr > best_val:
            best_val, best_ep = val_psnr, ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_ck = dict(orig_ck)
            best_ck["model"] = best_state
            best_ck["epoch"] = int(orig_ck.get("epoch", 0)) + ep
            best_ck["train_loss"] = float(train_loss)
            best_ck["uieb_val_crop256_psnr"] = float(val_psnr)
            best_ck["uieb_finetune_epoch"] = ep
            torch.save(best_ck, args.out / "best.pt")
            (args.out / "history.json").write_text(
                json.dumps({"hist": hist, "best_epoch": best_ep,
                            "best_val_crop256_psnr": best_val,
                            "step0_val_crop256_psnr": base_crop,
                            "args": vars(args)}, indent=2, default=str), encoding="utf-8")
            print(f"[uiebe] new best ep{ep} val_psnr={val_psnr:.4f} -> {args.out/'best.pt'}",
                  flush=True)

    last_ck = dict(orig_ck)
    last_ck["model"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    last_ck["uieb_finetune_epoch"] = args.epochs
    torch.save(last_ck, args.out / "last.pt")
    print(f"[uiebe] done {time.time()-t0:.0f}s best_ep={best_ep} best_val={best_val:.4f}", flush=True)

    if args.eval_test:
        # reload best and evaluate full-image protocol (PSNR/SSIM) on full-res val UIEB + all 1,352 test pairs
        best_model, _, _, _, _ = xbench.load_model(args.out / "best.pt", device)
        val_full = eval_split_psnr_ssim(best_model, args.data, "val", device, names=val_names,
                                        log_every=max(len(val_names), 1))
        print(f"[uiebe] FULL-RES val {args.source}: psnr={val_full['psnr_groups'].get(args.source):.4f} "
              f"ssim={val_full['ssim_groups'].get(args.source):.5f}", flush=True)
        res = eval_split_psnr_ssim(best_model, args.data, "test", device, log_every=100)
        summary = {"tag": "uieb_expert_best", "n": res["n"],
                   "psnr_pooled": res["psnr_pooled"], "psnr_groups": res["psnr_groups"],
                   "ssim_pooled": res["ssim_pooled"], "ssim_groups": res["ssim_groups"],
                   "best_epoch": best_ep, "val_crop256_uieb_psnr": best_val,
                   "step0_val_crop256_uieb_psnr": base_crop,
                   "val_full_uieb_psnr": val_full["psnr_groups"].get(args.source),
                   "val_full_uieb_ssim": val_full["ssim_groups"].get(args.source)}
        (args.out / "test_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        np.savez_compressed(args.out / "test_pred_metrics.npz",
                            names=np.array(res["names"]), groups=np.array(res["groups"]),
                            psnr=res["psnr"], ssim=res["ssim"])
        print("[uiebe] TEST SUMMARY " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
