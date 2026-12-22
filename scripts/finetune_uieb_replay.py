"""UIEB-heavy mixed replay fine-tune from the NORES checkpoint.

Motivation: a UIEB-only specialist lifted UIEB test from 21.12 (P14) to 21.90
PSNR (+0.78) but catastrophic forgetting on EUVP/coral (-3.4 / -7.2 dB) made
global routing barely positive (+0.05 dB oracle). Here the UIEB fine-tune is
mixed with replay of the original training distribution so one checkpoint can
lift UIEB without losing EUVP/coral.

Batch composition is controlled by `--mix uieb,euvp,coral` (e.g. 0.5,0.45,0.05)
using a WeightedRandomSampler over the three source subsets; each epoch runs
`--steps` batches of 48 = 1,440 samples, i.e. ~1 pass over the 712 UIEB pairs
plus replay. Same losses/optimizer as NORES (`L1 + 0.1 grad + 0.05 perceptual`,
AdamW with cosine lr), crop 256 with flip/rot augmentation.

Optional output anchor (`--anchor-w`): on non-UIEB samples (euvp/coral) add
`anchor_w * L1(student(x), frozen_base(x))` so replay preserves the base
predictions and limits forgetting.

Per-epoch model selection uses a batched 256x256 centre-crop PSNR over the
whole validation split (all 1,352 pairs), reporting per-group and weighted
PSNR. The best checkpoint is finally evaluated on the full-resolution 1,352
test pairs with PSNR/SSIM (pad_to /8, clamp) and saved with per-image arrays.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader, Dataset, WeightedRandomSampler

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
GROUP_W = {"coral": 74.0, "uieb": 89.0, "euvp": 1189.0}
MIX_ORDER = ("uieb", "euvp", "coral")


def group_of(name: str) -> str:
    if name.startswith("video"):
        return "coral"
    if name.startswith("uieb"):
        return "uieb"
    if name.startswith("euvp"):
        return "euvp"
    return "other"


def in_group(name: str, grp: str) -> bool:
    return group_of(name) == grp


class GroupPairs(EnhancePairs):
    """EnhancePairs filtered to one semantic group (coral/uieb/euvp)."""

    def __init__(self, root, split, grp, crop, augment):
        super().__init__(root, split, crop=crop, augment=augment, source=None)
        self.names = [n for n in self.names if in_group(n, grp)]


class LabeledDataset(Dataset):
    def __init__(self, ds: Dataset, gid: int):
        self.ds = ds
        self.gid = gid

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        x, y = self.ds[i]
        return x, y, self.gid


def center_crop_arrays(inp: Path, tgt: Path, size: int = 256):
    def one(p: Path):
        im = Image.open(p).convert("RGB")
        w, h = im.size
        s = size / min(w, h)
        nw, nh = max(size, int(round(w * s))), max(size, int(round(h * s)))
        if (nw, nh) != (w, h):
            im = im.resize((nw, nh), Image.BICUBIC)
        w, h = im.size
        left, top = (w - size) // 2, (h - size) // 2
        return np.asarray(im.crop((left, top, left + size, top + size)), dtype=np.uint8)
    return one(inp), one(tgt)


def prepare_val_cache(data: Path, size: int = 256, workers: int = 6, limit: int = 0):
    inp_dir = data / "val" / "input"
    tgt_dir = data / "val" / "target"
    names = sorted(p.name for p in inp_dir.iterdir() if p.is_file())
    if limit:
        names = names[:limit]
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        pairs = list(ex.map(lambda n: center_crop_arrays(inp_dir / n, tgt_dir / n, size), names))
    xs = np.stack([p[0] for p in pairs]).astype(np.float32) / 255.0
    ys = np.stack([p[1] for p in pairs]).astype(np.float32) / 255.0
    gs = np.array([group_of(n) for n in names])
    print(f"[replay] val cache n={len(names)} groups={ {g: int((gs == g).sum()) for g in GROUPS} } "
          f"({time.time() - t0:.0f}s)", flush=True)
    return xs, ys, gs, names


@torch.inference_mode()
def eval_crop_batched(model, xs, ys, gs, device, batch: int = 32):
    model.eval()
    n = len(xs)
    psnr = np.zeros(n, dtype=np.float64)
    for s in range(0, n, batch):
        e = min(s + batch, n)
        x = torch.from_numpy(xs[s:e]).permute(0, 3, 1, 2).to(device)
        y = torch.from_numpy(ys[s:e]).permute(0, 3, 1, 2).to(device)
        pred = model(x).float().clamp(0.0, 1.0)
        mse = ((pred - y) ** 2).flatten(1).mean(1).clamp_min(1e-12)
        psnr[s:e] = (10.0 * torch.log10(1.0 / mse)).cpu().numpy()
    out = {"per_group": {g: float(psnr[gs == g].mean()) for g in GROUPS},
           "weighted": float(sum(GROUP_W[g] * psnr[gs == g].mean() for g in GROUPS)
                             / sum(GROUP_W.values())),
           "pooled": float(psnr.mean()), "n": int(n)}
    return out


def eval_test_full(model, data: Path, device, log_every: int = 100, limit: int = 0):
    inp_dir = data / "test" / "input"
    tgt_dir = data / "test" / "target"
    names = sorted(p.name for p in inp_dir.iterdir() if p.is_file())
    if limit:
        names = names[:limit]
    rec_psnr = np.zeros(len(names), dtype=np.float64)
    rec_ssim = np.zeros(len(names), dtype=np.float64)
    grp = np.array([group_of(n) for n in names])
    model.eval()
    t0 = time.time()
    with torch.inference_mode():
        for i, fname in enumerate(names):
            a_np, b_np = xbench.prepare(inp_dir / fname, tgt_dir / fname, "full", 256)
            h, w = a_np.shape[:2]
            x = xbench.to_tensor(xbench.pad_to(a_np)).unsqueeze(0).to(device)
            gt = xbench.to_tensor(b_np).unsqueeze(0).to(device).float()
            pred = model(x)[:, :, :h, :w].float().clamp(0.0, 1.0)
            rec_psnr[i] = float(calculate_psnr(pred, gt))
            rec_ssim[i] = float(calculate_ssim(pred, gt))
            if (i + 1) % log_every == 0 or i + 1 == len(names):
                el = time.time() - t0
                print(f"    [eval test] {i+1}/{len(names)} {el:.0f}s ({el/(i+1):.2f}s/img)", flush=True)
    def wm(v):
        return float(sum(GROUP_W[g] * v[grp == g].mean() for g in GROUPS) / sum(GROUP_W.values()))
    summary = {
        "n": len(names),
        "psnr_pooled": float(rec_psnr.mean()), "psnr_weighted": wm(rec_psnr),
        "psnr_groups": {g: float(rec_psnr[grp == g].mean()) for g in GROUPS if (grp == g).any()},
        "ssim_pooled": float(rec_ssim.mean()), "ssim_weighted": wm(rec_ssim),
        "ssim_groups": {g: float(rec_ssim[grp == g].mean()) for g in GROUPS if (grp == g).any()},
    }
    return summary, names, grp, rec_psnr, rec_ssim


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--steps", type=int, default=30, help="batches per epoch (batch 48 -> 1440 samples)")
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--min-lr", type=float, default=5e-6)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mix", default="0.50,0.45,0.05", help="uieb,euvp,coral sampling ratios")
    ap.add_argument("--anchor-w", type=float, default=0.0)
    ap.add_argument("--anchor-groups", default="euvp,coral")
    ap.add_argument("--grad-w", type=float, default=0.1)
    ap.add_argument("--perc-w", type=float, default=0.05)
    ap.add_argument("--val-batch", type=int, default=32)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--val-limit", type=int, default=0)
    ap.add_argument("--eval-test", action="store_true")
    ap.add_argument("--test-limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    mix = [float(x) for x in args.mix.split(",")]
    if len(mix) != 3 or sum(mix) <= 0:
        raise SystemExit("--mix needs uieb,euvp,coral weights")
    mix = [m / sum(mix) for m in mix]
    anchor_ids = []
    ag = {s.strip() for s in args.anchor_groups.split(",") if s.strip()}
    if "euvp" in ag:
        anchor_ids.append(1)
    if "coral" in ag:
        anchor_ids.append(2)
    print(f"[replay] mix uieb/euvp/coral={['%.3f' % m for m in mix]} anchor_w={args.anchor_w} "
          f"anchor_groups={ag} lr={args.lr}", flush=True)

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
    print(f"[replay] loaded {args.ckpt} params={n_param/1e6:.3f}M trainable={n_train/1e6:.3f}M "
          f"epoch={meta.get('epoch')} val={meta.get('val_loss')}", flush=True)

    base_model = None
    if args.anchor_w > 0:
        base_model, _, _, _, _ = xbench.load_model(args.ckpt, device)
        base_model.eval()
        for p in base_model.parameters():
            p.requires_grad_(False)
        print("[replay] frozen base model loaded for output anchor", flush=True)

    gid_of_group = {"uieb": 0, "euvp": 1, "coral": 2}
    dsets = []
    weights = []
    for gi, g in enumerate(MIX_ORDER):
        ds = GroupPairs(args.data, "train", g, crop=args.crop, augment=True)
        print(f"[replay] train {g} pairs = {len(ds)}", flush=True)
        if len(ds) == 0:
            raise SystemExit(f"no train pairs for {g}")
        dsets.append(LabeledDataset(ds, gi))
    concat = ConcatDataset(dsets)
    for gi, ds in enumerate(dsets):
        weights.extend([mix[gi] / len(ds)] * len(ds))
    weights_t = torch.tensor(weights, dtype=torch.double)
    num_samples = args.steps * args.batch
    gen = torch.Generator()
    gen.manual_seed(args.seed)
    sampler = WeightedRandomSampler(weights_t, num_samples=num_samples, replacement=True, generator=gen)
    loader_kw = dict(num_workers=args.workers, pin_memory=device.type == "cuda",
                     drop_last=True, persistent_workers=args.workers > 0,
                     prefetch_factor=4 if args.workers > 0 else None)
    if args.workers > 0:
        loader_kw["multiprocessing_context"] = "spawn"
    train_loader = DataLoader(concat, batch_size=args.batch, sampler=sampler, **loader_kw)
    print(f"[replay] steps/epoch = {args.steps} samples/epoch = {num_samples}", flush=True)

    xs, ys, gs, val_names = prepare_val_cache(args.data, size=args.crop, workers=args.workers,
                                              limit=args.val_limit)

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

    base_val = eval_crop_batched(model, xs, ys, gs, device, args.val_batch)
    print(f"[replay] step0 val crop256 weighted={base_val['weighted']:.4f} groups="
          f"{ {k: round(v, 4) for k, v in base_val['per_group'].items()} }", flush=True)

    best_val = -1e9
    best_ep = 0
    hist = []
    for ep in range(1, args.epochs + 1):
        model.train()
        tot, cnt, nstep = 0.0, 0, 0
        te = time.time()
        for step, (rgb, tgt, gid) in enumerate(train_loader):
            rgb = rgb.to(device, non_blocking=True)
            tgt = tgt.to(device, non_blocking=True)
            gid = gid.to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=amp_on):
                pred = model(rgb)
                loss = F.l1_loss(pred, tgt) + args.grad_w * v7.gradient_loss(pred, tgt)
                if perceptual is not None:
                    loss = loss + args.perc_w * perceptual(pred, tgt)
                if base_model is not None:
                    amask = torch.zeros_like(gid, dtype=torch.bool)
                    for aid in anchor_ids:
                        amask |= (gid == aid)
                    if amask.any():
                        with torch.no_grad():
                            base_pred = base_model(rgb[amask]).detach()
                        loss = loss + args.anchor_w * F.l1_loss(pred[amask], base_pred)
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
        val = eval_crop_batched(model, xs, ys, gs, device, args.val_batch)
        val_psnr = val["weighted"]
        hist.append({"epoch": ep, "train_loss": train_loss, "val_weighted": val_psnr,
                     "val_groups": val["per_group"], "lr": lr_now,
                     "sec_train": round(t_train, 1)})
        print(f"[replay] ep {ep}/{args.epochs} train={train_loss:.5f} "
              f"val_w={val_psnr:.4f} coral={val['per_group']['coral']:.3f} "
              f"uieb={val['per_group']['uieb']:.3f} euvp={val['per_group']['euvp']:.3f} "
              f"lr={lr_now:.2e} train_s={t_train:.0f} total_s={time.time()-t0:.0f}", flush=True)
        if val_psnr > best_val:
            best_val, best_ep = val_psnr, ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_ck = dict(orig_ck)
            best_ck["model"] = best_state
            best_ck["epoch"] = int(orig_ck.get("epoch", 0)) + ep
            best_ck["train_loss"] = float(train_loss)
            best_ck["replay_val_weighted"] = float(val_psnr)
            best_ck["replay_mix"] = mix
            best_ck["replay_anchor_w"] = float(args.anchor_w)
            best_ck["replay_epoch"] = ep
            torch.save(best_ck, args.out / "best.pt")
            (args.out / "history.json").write_text(
                json.dumps({"hist": hist, "best_epoch": best_ep,
                            "best_val_weighted": best_val,
                            "step0_val_weighted": base_val["weighted"],
                            "step0_val_groups": base_val["per_group"],
                            "mix": mix, "anchor_w": args.anchor_w,
                            "args": vars(args)}, indent=2, default=str), encoding="utf-8")
            print(f"[replay] new best ep{ep} val_w={val_psnr:.4f} -> {args.out/'best.pt'}", flush=True)

    last_ck = dict(orig_ck)
    last_ck["model"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    last_ck["replay_epoch"] = args.epochs
    torch.save(last_ck, args.out / "last.pt")
    print(f"[replay] done {time.time()-t0:.0f}s best_ep={best_ep} best_val={best_val:.4f}", flush=True)

    if args.eval_test:
        best_model, _, _, _, _ = xbench.load_model(args.out / "best.pt", device)
        summary, names, grp, psnr, ssim = eval_test_full(best_model, args.data, device, limit=args.test_limit)
        summary.update({"tag": "uieb_replay_best", "best_epoch": best_ep,
                        "best_val_weighted_crop256": best_val,
                        "step0_val_weighted_crop256": base_val["weighted"],
                        "step0_val_groups": base_val["per_group"],
                        "step0_val_crop256_groups": base_val["per_group"],
                        "mix": mix, "anchor_w": args.anchor_w})
        (args.out / "test_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        np.savez_compressed(args.out / "test_pred_metrics.npz", names=np.array(names),
                            groups=grp, psnr=psnr, ssim=ssim)
        print("[replay] TEST SUMMARY " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
