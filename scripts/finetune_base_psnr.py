"""P12 step2: PSNR-aligned short fine-tune of the NORES base.

Freezes the encoder (enc1/enc2/enc3/ssm) and fine-tunes decoder + FineSSM head
with pixel MSE (small lr, 3 epochs), early-stopped on val PSNR (256 centre crop).
Saves checkpoints bit-compatible with xbench.load_model (preserves metadata).
Then optionally evaluates full test PSNR (pooled/grouped) if --eval-test.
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
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, WeightedRandomSampler

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parents[1] / "data" / "video131", HERE.parents[1] / "scripts"):
    if str(_p) not in sys.path and Path(_p).exists():
        sys.path.insert(0, str(_p))

import xbench  # noqa: E402
import train_rgb_v7 as v7  # noqa: E402
from dataset_enhance import EnhancePairs  # noqa: E402
from probe_affine_ceiling import psnr_per_image  # noqa: E402


class ValPairs(EnhancePairs):
    """256 centre crop val view (same as EvalPairs)."""
    def __init__(self, root, split="val", size=256):
        super().__init__(root, split, crop=None, augment=False)
        self.size = size

    def __getitem__(self, i):
        name = self.names[i]
        im = Image.open(self.root / "input" / name).convert("RGB")
        w, h = im.size
        s = self.size / min(w, h)
        if s < 1.0:
            im = im.resize((max(self.size, int(round(w * s))),
                            max(self.size, int(round(h * s)))), Image.Resampling.BICUBIC)
        w, h = im.size
        left, top = (w - self.size) // 2, (h - self.size) // 2
        a = np.asarray(im.crop((left, top, left + self.size, top + self.size)))
        t = Image.open(self.root / "target" / name).convert("RGB")
        w, h = t.size
        s = self.size / min(w, h)
        if s < 1.0:
            t = t.resize((max(self.size, int(round(w * s))),
                          max(self.size, int(round(h * s)))), Image.Resampling.BICUBIC)
        w, h = t.size
        left, top = (w - self.size) // 2, (h - self.size) // 2
        b = np.asarray(t.crop((left, top, left + self.size, top + self.size)))
        return (torch.from_numpy(a.transpose(2, 0, 1).astype(np.float32) / 255.0),
                torch.from_numpy(b.transpose(2, 0, 1).astype(np.float32) / 255.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--val-batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--source-weight", default="video=5")
    ap.add_argument("--freeze", default="enc", choices=["enc", "none"],
                    help="enc: freeze enc1/2/3+ssm; none: full model")
    ap.add_argument("--loss", default="mse", choices=["mse", "mse_grad"])
    ap.add_argument("--grad-w", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--amp", action="store_true", default=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-steps", type=int, default=0, help="smoke only: cap train steps/epoch")
    ap.add_argument("--eval-test", action="store_true")
    ap.add_argument("--tag", default="p12")
    args = ap.parse_args()

    v7.set_seed(args.seed); np.random.seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    args.out.mkdir(parents=True, exist_ok=True)

    model, meta, kwargs, n_param, _ = xbench.load_model(args.ckpt, device)
    model.train()
    print(f"[p12] loaded {args.ckpt} params={n_param/1e6:.3f}M kwargs={kwargs} "
          f"meta_epoch={meta.get('epoch')} val={meta.get('val_loss')}", flush=True)

    # freeze / unfreeze
    for p in model.parameters():
        p.requires_grad_(False)
    trainable = []
    for name, p in model.named_parameters():
        ok = False
        if name.startswith("net."):
            if args.freeze == "none":
                ok = True
            else:
                ok = any(name.startswith(pre) for pre in ("net.dec2", "net.dec1", "net.out"))
        else:
            ok = True  # FineSSM branch head params
        if ok:
            p.requires_grad_(True); trainable.append(name)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[p12] trainable params={n_train/1e6:.3f}M ({len(trainable)} tensors), freeze={args.freeze}", flush=True)
    print(f"[p12] unfrozen: {trainable[:8]} ...", flush=True)

    # data
    train_ds = EnhancePairs(args.data, "train", crop=args.crop, augment=True)
    val_ds = ValPairs(args.data, "val", size=args.crop)
    sampler = None
    if args.source_weight:
        wmap = {k.strip(): float(v) for k, v in (kv.split("=") for kv in args.source_weight.split(","))}
        srcs = [n.split("__", 1)[0] for n in train_ds.names]
        w = torch.tensor([wmap.get(s, 1.0) for s in srcs], dtype=torch.double)
        sampler = WeightedRandomSampler(w, num_samples=len(w), replacement=True)
        print(f"[p12] sampler effective: " + " ".join(
            f"{s}:{sum(wmap.get(x,1.0) for x in srcs if x == s):.0f}" for s in sorted(set(srcs))), flush=True)
    pin = device.type == "cuda"
    mp_ctx = "spawn" if args.workers > 0 else None
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=sampler is None, sampler=sampler,
                              num_workers=args.workers, drop_last=True, pin_memory=pin,
                              multiprocessing_context=mp_ctx, persistent_workers=args.workers > 0,
                              prefetch_factor=4 if args.workers > 0 else None)
    val_loader = DataLoader(val_ds, batch_size=args.val_batch, shuffle=False,
                            num_workers=max(1, args.workers // 2), drop_last=False, pin_memory=pin,
                            multiprocessing_context=mp_ctx, persistent_workers=args.workers > 0)
    print(f"[p12] train={len(train_ds)} val={len(val_ds)} ({time.time()-t0:.0f}s)", flush=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=1, min_lr=1e-6)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")
    except AttributeError:
        scaler = torch.cuda.amp.GradScaler(enabled=args.amp and device.type == "cuda")

    orig_ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    best_val = -1e9; best_state = None; best_ep = 0
    hist = []
    for ep in range(1, args.epochs + 1):
        model.train()
        tot, cnt, nstep = 0.0, 0, 0
        torch.cuda.synchronize() if device.type == "cuda" else None
        te = time.time()
        for step, batch in enumerate(train_loader):
            rgb = batch[0].to(device, non_blocking=True)
            tgt = batch[1].to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=args.amp and device.type == "cuda"):
                pred = model(rgb)
                loss = F.mse_loss(pred, tgt)
                if args.loss == "mse_grad" and args.grad_w > 0:
                    loss = loss + args.grad_w * v7.gradient_loss(pred, tgt)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += float(loss.item()) * rgb.size(0); cnt += rgb.size(0); nstep += 1
            if (step + 1) % 50 == 0:
                el = time.time() - te
                print(f"  [ep{ep}] step {step+1}/{len(train_loader)} loss={tot/cnt:.5f} "
                      f"{el:.0f}s ({el/(step+1):.2f}s/step)", flush=True)
            if args.max_steps and nstep >= args.max_steps:
                break
        train_loss = tot / max(cnt, 1)

        model.eval()
        vtot, vcnt = 0.0, 0
        with torch.inference_mode():
            for batch in val_loader:
                rgb = batch[0].to(device, non_blocking=True)
                tgt = batch[1].to(device, non_blocking=True)
                pred = model(rgb)
                mse = (pred.float() - tgt.float()).pow(2).mean(dim=(1, 2, 3))
                vtot += float(mse.sum().item()); vcnt += rgb.size(0)
        val_mse = vtot / max(vcnt, 1)
        val_psnr = float(-10.0 * np.log10(max(val_mse, 1e-12)))
        sched.step(val_mse)
        hist.append({"epoch": ep, "train_mse": train_loss, "val_mse": val_mse,
                     "val_psnr": val_psnr, "lr": opt.param_groups[0]["lr"]})
        print(f"[p12] epoch {ep}/{args.epochs} train_mse={train_loss:.6f} "
              f"val_psnr={val_psnr:.4f} lr={opt.param_groups[0]['lr']:.2e} "
              f"({time.time()-te:.0f}s)", flush=True)
        if val_psnr > best_val:
            best_val = val_psnr; best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            ck = dict(orig_ck)
            ck["model"] = best_state
            ck["epoch"] = int(orig_ck.get("epoch", 0)) + ep
            ck["val_loss"] = float(val_mse)
            ck["train_loss"] = float(train_loss)
            ck["finetune"] = {"from": str(args.ckpt), "lr": args.lr, "loss": args.loss,
                              "grad_w": args.grad_w, "freeze": args.freeze,
                              "best_ep": ep, "val_psnr": best_val, "tag": args.tag}
            torch.save(ck, args.out / "best.pt")
            print(f"  -> new best val_psnr {val_psnr:.4f}, saved {args.out/'best.pt'}", flush=True)
        torch.save({"epoch": ep, "model": model.state_dict()}, args.out / "last.pt")

    (args.out / "finetune_history.json").write_text(json.dumps(
        {"args": vars(args) | {"data": str(args.data), "ckpt": str(args.ckpt), "out": str(args.out)},
         "history": hist, "best_val_psnr": best_val, "best_ep": best_ep}, indent=2), encoding="utf-8")

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    if args.eval_test:
        tr = time.time()
        files = sorted(p.name for p in (args.data / "test" / "input").iterdir() if p.is_file())
        ps, grps = [], []
        with torch.inference_mode():
            for i, fname in enumerate(files, 1):
                g, _, _ = xbench.parse_name(fname)
                if g not in ("coral", "uieb", "euvp"):
                    continue
                a_np, b_np = xbench.prepare(args.data / "test/input" / fname,
                                            args.data / "test/target" / fname, "full", 256)
                h, w = a_np.shape[:2]
                x = xbench.to_tensor(xbench.pad_to(a_np)).unsqueeze(0).to(device)
                gt = xbench.to_tensor(xbench.pad_to(b_np)).unsqueeze(0).to(device)
                pred = model(x).clamp(0, 1)[:, :, :h, :w]
                ps.append(float(psnr_per_image(pred.float(), gt[:, :, :h, :w].float())[0]))
                grps.append(g)
                if i % 100 == 0:
                    el = time.time() - tr
                    print(f"  [eval] {i}/{len(files)} {el:.0f}s eta {el/i*(len(files)-i):.0f}s", flush=True)
        ps = np.array(ps); grps = np.array(grps)
        res = {"pooled": float(ps.mean()),
               "groups": {g: float(ps[grps == g].mean()) for g in ("coral", "uieb", "euvp")},
               "n": int(len(ps))}
        print(f"[p12] TEST PSNR pooled={res['pooled']:.4f} groups={res['groups']} "
              f"({time.time()-tr:.0f}s)", flush=True)
        (args.out / "eval_test_psnr.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[p12] done {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
