#!/usr/bin/env python3
"""Stage 1C: stronger spatial temporal-fusion teacher on UVMulti (base32, 64 ep).

Based on the Stage-1B script (same data/cache/arms); adds checkpoint saving for
reuse in distillation and longer/larger teacher training.

Question: if adjacent raw frames are optically aligned to the center frame and
fed to a small spatial residual network (on top of frozen NORES output y0),
do they improve the center-frame reconstruction beyond the center frame alone?

Arms (all share the same 14-channel spatial residual U-Net and training recipe):
  center : [y0_c, raw_c, 0, 0, 0, 0]                       (single-frame baseline)
  nbr    : [y0_c, raw_c, warp(raw_{t-1}), warp(raw_{t+1}), m_p, m_n]
  gtnbr  : [y0_c, raw_c, warp(gt_{t-1}),  warp(gt_{t+1}),  m_p, m_n]  (oracle)
  shuf   : same slots filled from a randomly permuted different-video triplet
           (channel/capacity control that breaks temporal correspondence)

Alignment cache: for every triplet in the 14 UVMulti_stage0 videos (158 per
video -> 2,212 triplets) we cache center raw, warped neighbor raw/GT, and
forward-backward consistency masks at 720x1280.  This is built once with
Farneback flow at half resolution (verified: warped neighbor raw PSNR to center
raw rises from ~25.9 to ~35.5 dB; warped neighbor GT to center GT ~32 dB).

Training: crop 256x256 random, batch 32, L1 on clamped y0+residual, AdamW
lr 2e-4 cosine to 1e-5, 32 epochs, 3 seeds, full-resolution val PSNR selection
(474 val frames), full-resolution test PSNR (474 test frames). Per-frame arrays
are saved for paired bootstrap.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------
# cache / alignment
# ----------------------------------------------------------------------------
def _imread_rgb(p: str) -> np.ndarray:
    b = cv2.imread(p, cv2.IMREAD_COLOR)
    if b is None:
        raise FileNotFoundError(p)
    return cv2.cvtColor(b, cv2.COLOR_BGR2RGB)


def _flow_half(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    h, w = a.shape[:2]
    ah = cv2.cvtColor(cv2.resize(a, (w // 2, h // 2), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    bh = cv2.cvtColor(cv2.resize(b, (w // 2, h // 2), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    return cv2.calcOpticalFlowFarneback(ah, bh, None, 0.5, 4, 21, 3, 7, 1.5, 0)


def _flow_up(f: np.ndarray, W: int, H: int) -> np.ndarray:
    return cv2.resize(f, (W, H), interpolation=cv2.INTER_LINEAR) * 2.0


def _warp(img: np.ndarray, fx: np.ndarray, fy: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return cv2.remap(img, xx + fx, yy + fy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _consistency_mask(f_half: np.ndarray, b_half: np.ndarray, W: int, H: int) -> np.ndarray:
    h2, w2 = f_half.shape[:2]
    yy, xx = np.mgrid[0:h2, 0:w2].astype(np.float32)
    bx = cv2.remap(b_half[..., 0], xx + f_half[..., 0], yy + f_half[..., 1],
                   cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    by = cv2.remap(b_half[..., 1], xx + f_half[..., 0], yy + f_half[..., 1],
                   cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    err = np.sqrt((f_half[..., 0] + bx) ** 2 + (f_half[..., 1] + by) ** 2)
    xw = xx + f_half[..., 0]
    yw = yy + f_half[..., 1]
    valid = (err < 1.5) & (xw >= 0) & (xw < w2 - 1) & (yw >= 0) & (yw < h2 - 1)
    m = (valid.astype(np.uint8)) * 255
    return cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)


def _init_worker():
    cv2.setNumThreads(1)


def _align_task(task):
    i, cpath, ppath, npath, pgpath, ngpath = task
    c = _imread_rgb(cpath)
    p = _imread_rgb(ppath)
    n = _imread_rgb(npath)
    pg = _imread_rgb(pgpath)
    ng = _imread_rgb(ngpath)
    H, W = c.shape[:2]
    fp = _flow_half(c, p)
    fn = _flow_half(c, n)
    bp = _flow_half(p, c)
    bn = _flow_half(n, c)
    Fp = _flow_up(fp, W, H)
    Fn = _flow_up(fn, W, H)
    wp = _warp(p, Fp[..., 0], Fp[..., 1])
    wn = _warp(n, Fn[..., 0], Fn[..., 1])
    wgp = _warp(pg, Fp[..., 0], Fp[..., 1])
    wgn = _warp(ng, Fn[..., 0], Fn[..., 1])
    mp = _consistency_mask(fp, bp, W, H)
    mn = _consistency_mask(fn, bn, W, H)
    chw = lambda a: np.ascontiguousarray(a.transpose(2, 0, 1))
    return (i, chw(c), chw(wp), chw(wn), chw(wgp), chw(wgn), mp, mn)


def make_triplets(frames_meta, limit_per_split: int = 0):
    """Group the stage1a frame list (video-consecutive, 160 frames each)."""
    groups = []
    last = None
    cur = []
    for idx, fr in enumerate(frames_meta):
        key = (fr["split"], fr["video"])
        if key != last:
            if cur:
                groups.append(cur)
            cur = []
            last = key
        cur.append(idx)
    if cur:
        groups.append(cur)
    triplets = []
    for g in groups:
        if len(g) < 3:
            continue
        f0 = frames_meta[g[0]]
        for k in range(1, len(g) - 1):
            triplets.append({"split": f0["split"], "video": f0["video"],
                             "t": k, "center_idx": g[k],
                             "prev_idx": g[k - 1], "next_idx": g[k + 1]})
    if limit_per_split and limit_per_split > 0:
        keep = []
        for sp in ["train", "val", "test"]:
            sel = [t for t in triplets if t["split"] == sp][:limit_per_split]
            keep.extend(sel)
        triplets = keep
    return triplets


def build_aligned_cache(args, triplets, frames_meta, cdir: Path):
    cdir.mkdir(parents=True, exist_ok=True)
    meta_p = cdir / "aligned_meta.json"
    N = len(triplets)
    if meta_p.exists() and not args.rebuild_cache:
        m = json.loads(meta_p.read_text())
        if m.get("n") == N and m.get("complete"):
            print(f"[s1b] aligned cache hit n={N}", flush=True)
            return m
    first = _imread_rgb(str(args.data / frames_meta[0]["raw"]))
    H, W = first.shape[:2]
    print(f"[s1b] building aligned cache N={N} {H}x{W} workers={args.cache_workers}", flush=True)
    need_gt = "gtnbr" in [h.strip() for h in args.heads.split(",")]
    names = ["center_raw", "prev_raw", "next_raw"]
    if need_gt:
        names += ["prev_gt", "next_gt"]
    arrs = {}
    for nm in names:
        arrs[nm] = np.lib.format.open_memmap(cdir / f"{nm}.npy", mode="w+",
                                             dtype=np.uint8, shape=(N, 3, H, W))
    for nm in ["mask_prev", "mask_next"]:
        arrs[nm] = np.lib.format.open_memmap(cdir / f"{nm}.npy", mode="w+",
                                             dtype=np.uint8, shape=(N, H, W))

    def path_of(idx, key):
        fr = frames_meta[idx]
        return str(args.data / fr[key])

    tasks = []
    for i, t in enumerate(triplets):
        tasks.append((i,
                      path_of(t["center_idx"], "raw"),
                      path_of(t["prev_idx"], "raw"),
                      path_of(t["next_idx"], "raw"),
                      path_of(t["prev_idx"], "gt"),
                      path_of(t["next_idx"], "gt")))
    t0 = time.time()
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.cache_workers, initializer=_init_worker) as pool:
        for k, out in enumerate(pool.imap(_align_task, tasks, chunksize=1)):
            i, c, wp, wn, wgp, wgn, mp_, mn_ = out
            arrs["center_raw"][i] = c
            arrs["prev_raw"][i] = wp
            arrs["next_raw"][i] = wn
            if need_gt:
                arrs["prev_gt"][i] = wgp
                arrs["next_gt"][i] = wgn
            arrs["mask_prev"][i] = mp_
            arrs["mask_next"][i] = mn_
            if (k + 1) % 200 == 0 or k + 1 == N:
                print(f"[s1b] aligned {k+1}/{N} ({time.time()-t0:.0f}s)", flush=True)
    for a in arrs.values():
        a.flush()
    del arrs
    (cdir / "triplets.json").write_text(json.dumps(triplets, indent=1), encoding="utf-8")
    meta = {"n": N, "h": H, "w": W, "complete": True,
            "n_by_split": {sp: sum(1 for t in triplets if t["split"] == sp)
                           for sp in ["train", "val", "test"]},
            "cache_seconds": round(time.time() - t0, 1)}
    meta_p.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


# ----------------------------------------------------------------------------
# model
# ----------------------------------------------------------------------------
class ConvBlock(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        g = 8 if cout % 8 == 0 else 1
        self.block = nn.Sequential(
            nn.Conv2d(cin, cout, 3, 1, 1, bias=False), nn.GroupNorm(g, cout), nn.SiLU(inplace=True),
            nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.GroupNorm(g, cout), nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class SpatialHead(nn.Module):
    def __init__(self, in_ch: int = 14, base: int = 24):
        super().__init__()
        b = base
        self.e1 = ConvBlock(in_ch, b)
        self.e2 = ConvBlock(b, 2 * b)
        self.e3 = ConvBlock(2 * b, 3 * b)
        self.e4 = ConvBlock(3 * b, 4 * b)
        self.mid = ConvBlock(4 * b, 4 * b)
        self.d3 = ConvBlock(4 * b + 3 * b, 3 * b)
        self.d2 = ConvBlock(3 * b + 2 * b, 2 * b)
        self.d1 = ConvBlock(2 * b + b, b)
        self.out = nn.Conv2d(b, 3, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    @staticmethod
    def _down(x):
        return F.avg_pool2d(x, 2, 2, ceil_mode=False)

    @staticmethod
    def _up(x):
        return F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(self._down(e1))
        e3 = self.e3(self._down(e2))
        e4 = self.e4(self._down(e3))
        # bottleneck at 1/16? Here 3 downsamples -> e4 at H/8; mid at H/8
        m = self.mid(e4)
        y = self.d3(torch.cat([self._up(m), e3], 1))
        y = self.d2(torch.cat([self._up(y), e2], 1))
        y = self.d1(torch.cat([self._up(y), e1], 1))
        return self.out(y)


# ----------------------------------------------------------------------------
# data pack (RAM)
# ----------------------------------------------------------------------------
class DataPack:
    def __init__(self, args, triplets, cdir: Path):
        self.args = args
        self.triplets = triplets
        self.N = len(triplets)
        self.H = args.h
        self.W = args.w
        heads = [h.strip() for h in args.heads.split(",") if h.strip()]
        self.need_gt_nbr = "gtnbr" in heads
        self.split_indices = {sp: np.array([i for i, t in enumerate(triplets) if t["split"] == sp], dtype=np.int64)
                              for sp in ["train", "val", "test"]}
        self.center_idx = np.array([t["center_idx"] for t in triplets], dtype=np.int64)
        self.video = np.array([t["video"] for t in triplets], dtype=object)

        def load(nm):
            return np.array(np.load(cdir / f"{nm}.npy", mmap_mode="r"))

        t0 = time.time()
        self.center_raw = load("center_raw")
        self.mask_prev = load("mask_prev")
        self.mask_next = load("mask_next")
        self.prev_raw = load("prev_raw")
        self.next_raw = load("next_raw")
        if self.need_gt_nbr:
            self.prev_gt = load("prev_gt")
            self.next_gt = load("next_gt")
        else:
            self.prev_gt = self.next_gt = None
        y0m = np.load(args.stage1a_cache / "y0_u8.npy", mmap_mode="r")
        gtm = np.load(args.stage1a_cache / "gt_u8.npy", mmap_mode="r")
        self.y0 = np.ascontiguousarray(y0m[self.center_idx])
        self.gt = np.ascontiguousarray(gtm[self.center_idx])
        del y0m, gtm
        # shuffle map: same split, different video
        rng = np.random.default_rng(1234)
        self.shuf = np.arange(self.N, dtype=np.int64)
        for sp, idxs in self.split_indices.items():
            for i in idxs:
                cand = [j for j in idxs if self.video[j] != self.video[i]]
                if not cand:
                    cand = [j for j in idxs if j != i]
                self.shuf[i] = int(cand[rng.integers(0, len(cand))]) if cand else int(i)
        print(f"[s1b] data pack loaded N={self.N} in {time.time()-t0:.1f}s "
              f"heads={heads} gt_nbr={self.need_gt_nbr}", flush=True)

    def _crop(self, idx: int, y: int, x: int, c: int):
        return self.center_raw[idx, :, y:y + c, x:x + c]

    def make_batch_train(self, idxs: np.ndarray, arm: str, rng, crop: int):
        B = len(idxs)
        x = np.empty((B, 14, crop, crop), dtype=np.float32)
        yb = np.empty((B, 3, crop, crop), dtype=np.float32)
        y0b = np.empty((B, 3, crop, crop), dtype=np.float32)
        H, W = self.H, self.W
        for b, i in enumerate(idxs):
            yy = int(rng.integers(0, H - crop + 1))
            xx = int(rng.integers(0, W - crop + 1))
            sl = (slice(yy, yy + crop), slice(xx, xx + crop))
            y0 = self.y0[i][:, sl[0], sl[1]]
            rc = self.center_raw[i][:, sl[0], sl[1]]
            if arm == "center":
                pr = nr = np.zeros_like(rc)
                mp = mn = np.zeros((crop, crop), dtype=np.uint8)
            elif arm == "nbr":
                pr = self.prev_raw[i][:, sl[0], sl[1]]
                nr = self.next_raw[i][:, sl[0], sl[1]]
                mp = self.mask_prev[i][sl]; mn = self.mask_next[i][sl]
            elif arm == "gtnbr":
                pr = self.prev_gt[i][:, sl[0], sl[1]]
                nr = self.next_gt[i][:, sl[0], sl[1]]
                mp = self.mask_prev[i][sl]; mn = self.mask_next[i][sl]
            elif arm == "shuf":
                j = int(self.shuf[i])
                pr = self.prev_raw[j][:, sl[0], sl[1]]
                nr = self.next_raw[j][:, sl[0], sl[1]]
                mp = self.mask_prev[j][sl]; mn = self.mask_next[j][sl]
            else:
                raise ValueError(arm)
            inv255 = 1.0 / 255.0
            x[b, 0:3] = y0 * inv255
            x[b, 3:6] = rc * inv255
            x[b, 6:9] = pr * inv255
            x[b, 9:12] = nr * inv255
            x[b, 12] = mp.astype(np.float32) * inv255
            x[b, 13] = mn.astype(np.float32) * inv255
            yb[b] = self.gt[i][:, sl[0], sl[1]] * inv255
            y0b[b] = y0 * inv255
        return x, yb, y0b

    def make_batch_eval(self, idxs: np.ndarray, arm: str):
        B = len(idxs)
        H, W = self.H, self.W
        x = np.empty((B, 14, H, W), dtype=np.float32)
        y0b = np.empty((B, 3, H, W), dtype=np.float32)
        gtb = np.empty((B, 3, H, W), dtype=np.float32)
        for b, i in enumerate(idxs):
            y0 = self.y0[i]
            rc = self.center_raw[i]
            if arm == "center":
                pr = nr = np.zeros_like(rc)
                mp = mn = np.zeros((H, W), dtype=np.uint8)
            elif arm == "nbr":
                pr, nr = self.prev_raw[i], self.next_raw[i]
                mp, mn = self.mask_prev[i], self.mask_next[i]
            elif arm == "gtnbr":
                pr, nr = self.prev_gt[i], self.next_gt[i]
                mp, mn = self.mask_prev[i], self.mask_next[i]
            elif arm == "shuf":
                j = int(self.shuf[i])
                pr, nr = self.prev_raw[j], self.next_raw[j]
                mp, mn = self.mask_prev[j], self.mask_next[j]
            else:
                raise ValueError(arm)
            inv255 = 1.0 / 255.0
            x[b, 0:3] = y0 * inv255
            x[b, 3:6] = rc * inv255
            x[b, 6:9] = pr * inv255
            x[b, 9:12] = nr * inv255
            x[b, 12] = mp.astype(np.float32) * inv255
            x[b, 13] = mn.astype(np.float32) * inv255
            y0b[b] = y0 * inv255
            gtb[b] = self.gt[i] * inv255
        return x, gtb, y0b


def psnr_array(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """pred/gt float32 (B,3,H,W) in [0,1] -> per-image PSNR (B,)."""
    mse = ((pred.astype(np.float64) - gt.astype(np.float64)) ** 2).mean(axis=(1, 2, 3))
    out = np.full(len(mse), 99.0, dtype=np.float64)
    ok = mse > 1e-12
    out[ok] = 10.0 * np.log10(1.0 / mse[ok])
    return out.astype(np.float32)


def eval_split(model: SpatialHead, pack: DataPack, split: str, arm: str, device, batch: int = 2):
    idxs = pack.split_indices[split]
    model.eval()
    res = np.zeros(len(idxs), dtype=np.float64)
    with torch.inference_mode():
        for s in range(0, len(idxs), batch):
            sel = idxs[s:s + batch]
            x, gt, y0 = pack.make_batch_eval(sel, arm)
            xt = torch.from_numpy(x).to(device)
            y0t = torch.from_numpy(y0).to(device)
            out = model(xt)
            pred = (y0t + out).clamp(0.0, 1.0).float().cpu().numpy()
            res[s:s + len(sel)] = psnr_array(pred, gt)
    return res


def train_one(args, pack: DataPack, head_name: str, seed: int, device, log_prefix=""):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    model = SpatialHead(in_ch=14, base=args.base).to(device)
    nparam = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=args.min_lr)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp and device.type == "cuda")
    tr = pack.split_indices["train"]
    hist = []
    best = (-1e9, 1, None)
    t_start = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = rng.permutation(tr)
        nb = len(perm) // args.batch
        if args.steps_limit and nb > args.steps_limit:
            nb = args.steps_limit
        tot = 0.0
        nseen = 0
        t_ep = time.time()
        for bi in range(nb):
            sel = perm[bi * args.batch:(bi + 1) * args.batch]
            xb, yb, y0b = pack.make_batch_train(sel, head_name, rng, args.crop)
            if args.nbr_drop > 0 and head_name in ("nbr", "shuf"):
                keep = rng.random(len(sel)) >= args.nbr_drop
                if not keep.all():
                    xb[~keep, 6:14] = 0.0
            xt = torch.from_numpy(xb).to(device, non_blocking=True)
            yt = torch.from_numpy(yb).to(device, non_blocking=True)
            y0t = torch.from_numpy(y0b).to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=args.amp and device.type == "cuda"):
                out = model(xt)
                pred = (y0t + out).clamp(0.0, 1.0)
                loss = F.l1_loss(pred, yt)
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
        train_l1 = tot / max(nseen, 1)
        dt = time.time() - t_ep
        if ep % args.eval_every == 0 or ep == args.epochs:
            pv = eval_split(model, pack, "val", head_name, device, batch=args.eval_batch)
            vm = float(pv.mean())
            hist.append({"epoch": ep, "train_l1": train_l1, "val_psnr": vm, "sec": round(dt, 1)})
            print(f"{log_prefix}[{head_name} s{seed}] ep{ep}/{args.epochs} l1={train_l1:.5f} "
                  f"val={vm:.4f} ep_s={dt:.0f}", flush=True)
            if vm > best[0]:
                best = (vm, ep, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        else:
            print(f"{log_prefix}[{head_name} s{seed}] ep{ep}/{args.epochs} l1={train_l1:.5f} ep_s={dt:.0f}", flush=True)
    model.load_state_dict(best[2])
    pt = eval_split(model, pack, "test", head_name, device, batch=args.eval_batch)
    print(f"{log_prefix}[{head_name} s{seed}] DONE best_ep={best[1]} val={best[0]:.4f} "
          f"test={pt.mean():.4f} param={nparam} total_s={time.time()-t_start:.0f}", flush=True)
    if getattr(args, "save_ckpt", 0):
        ckdir = args.out / "ckpt"
        ckdir.mkdir(exist_ok=True)
        torch.save({"state_dict": best[2], "head": head_name, "seed": seed,
                    "best_epoch": best[1], "val_psnr": best[0],
                    "test_psnr": float(pt.mean()), "param": nparam,
                    "config": {"epochs": args.epochs, "batch": args.batch, "crop": args.crop,
                               "lr": args.lr, "base": args.base, "nbr_drop": args.nbr_drop}},
                   ckdir / f"{head_name}_s{seed}.pt")
    return {"name": head_name, "seed": seed, "param": nparam,
            "best_epoch": best[1], "val_psnr": best[0], "test_psnr": float(pt.mean()),
            "hist": hist}, pt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("/project/liuziang/datasets/UVMulti_stage0"))
    ap.add_argument("--stage1a-cache", type=Path,
                    default=Path("/project/liuziang/ARC-Depth/phys_head/results_E/uvmulti_stage1a/cache"))
    ap.add_argument("--out", type=Path, default=Path("/project/liuziang/ARC-Depth/phys_head/results_E/uvmulti_stage1b"))
    ap.add_argument("--heads", default="center,nbr,gtnbr,shuf")
    ap.add_argument("--seeds", default="42,43,44")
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
    ap.add_argument("--tag", default="uvmulti_stage1c")
    ap.add_argument("--save-ckpt", type=int, default=1)
    ap.add_argument("--nbr-drop", type=float, default=0.0,
                    help="during training, zero neighbor raw+mask channels (6:14) per sample with this prob")
    args = ap.parse_args()

    torch.set_num_threads(min(8, os.cpu_count() or 8))
    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)
    cache_dir = args.out / "aligned"

    meta1a = json.loads((args.stage1a_cache / "cache_meta.json").read_text())
    frames_meta = meta1a["frames"]
    triplets = make_triplets(frames_meta, args.limit_per_split)
    print(f"[s1b] triplets={len(triplets)} by split="
          f"{ {sp: sum(1 for t in triplets if t['split']==sp) for sp in ['train','val','test']} }", flush=True)
    ameta = build_aligned_cache(args, triplets, frames_meta, cache_dir)
    args.h, args.w = ameta["h"], ameta["w"]
    pack = DataPack(args, triplets, cache_dir)

    # baseline y0 test PSNR (for reference)
    te = pack.split_indices["test"]
    base_psnr = np.zeros(len(te), dtype=np.float64)
    for k, i in enumerate(te):
        base_psnr[k] = psnr_array((pack.y0[i][None].astype(np.float32) / 255.0),
                                  (pack.gt[i][None].astype(np.float32) / 255.0))[0]
    print(f"[s1b] base y0 test PSNR {base_psnr.mean():.4f}", flush=True)

    heads = [h.strip() for h in args.heads.split(",") if h.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    results = {"tag": args.tag,
               "config": {"epochs": args.epochs, "batch": args.batch, "crop": args.crop,
                          "lr": args.lr, "min_lr": args.min_lr, "wd": args.wd, "base_ch": args.base,
                          "nbr_drop": args.nbr_drop,
                          "heads": heads, "seeds": seeds, "n_heads": len(heads)},
               "n": {sp: int(len(pack.split_indices[sp])) for sp in ["train", "val", "test"]},
               "base_test": {"psnr": float(base_psnr.mean()),
                             "by_video": {str(v): float(base_psnr[pack.video[te] == v].mean())
                                          for v in sorted(set(pack.video[te]))}},
               "heads": {}}
    arrays = {"base_test": base_psnr.astype(np.float32),
              "test_video": np.array([str(v) for v in pack.video[te]]),
              "test_t": np.array([t["t"] for i, t in enumerate(triplets) if t["split"] == "test"])}
    out_json = args.out / f"{args.tag}_oracle.json"
    out_npz = args.out / f"{args.tag}_per_frame.npz"
    if out_npz.exists() and out_json.exists():
        try:
            z = np.load(out_npz, allow_pickle=True)
            for k in z.files:
                arrays[k] = z[k]
            prev = json.loads(out_json.read_text())
            if prev.get("n") == results["n"]:
                results["heads"] = prev.get("heads", {})
                print(f"[s1b] resume: loaded {len(arrays)} arrays, "
                      f"heads={list(results['heads'])}", flush=True)
        except Exception as exc:
            print(f"[s1b] resume skipped: {exc}", flush=True)

    for seed in seeds:
        for head in heads:
            key = f"{head}_s{seed}"
            if f"{key}_test_psnr" in arrays:
                print(f"[s1b] skip existing {key}", flush=True)
                continue
            run, pt = train_one(args, pack, head, seed, device, log_prefix="[s1b] ")
            arrays[f"{key}_test_psnr"] = pt.astype(np.float32)
            hres = results["heads"].setdefault(head, {"seeds": []})
            hres["seeds"].append(run)
            all_tp = [r["test_psnr"] for r in hres["seeds"]]
            all_vp = [r["val_psnr"] for r in hres["seeds"]]
            hres["test_psnr_mean"] = float(np.mean(all_tp))
            hres["test_psnr_std"] = float(np.std(all_tp))
            hres["val_psnr_mean"] = float(np.mean(all_vp))
            hres["test_delta_base"] = float(np.mean(all_tp) - base_psnr.mean())
            # per-video mean over seeds so far
            byv = {}
            k_avail = [f"{head}_s{s}_test_psnr" for s in seeds if f"{head}_s{s}_test_psnr" in arrays]
            for v in sorted(set(pack.video[te])):
                m = pack.video[te] == v
                byv[str(v)] = float(np.mean([arrays[k][m].mean() for k in k_avail]))
            hres["test_by_video"] = byv
            out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
            np.savez_compressed(out_npz, **arrays)
            print(f"[s1b] saved {key}; {head} mean so far {hres['test_psnr_mean']:.4f}", flush=True)

    # paired bootstrap comparisons (paired by frame; average over available seeds)
    rng = np.random.default_rng(42)
    def seed_avg(head):
        ks = [f"{head}_s{s}_test_psnr" for s in seeds if f"{head}_s{s}_test_psnr" in arrays]
        if not ks:
            return None
        return np.mean([arrays[k].astype(np.float64) for k in ks], axis=0)

    def boot_ci(d, nboot=20000):
        bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(nboot)])
        return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]

    summary = {}
    c_arr = seed_avg("center")
    for h in heads:
        a = seed_avg(h)
        if a is None or c_arr is None:
            continue
        d = a - c_arr
        summary[h] = {"test_mean": float(a.mean()), "delta_center": float(d.mean()),
                      "ci95_center": boot_ci(d),
                      "win_rate_vs_center": float((d > 0).mean()),
                      "by_video": {str(v): float(a[pack.video[te] == v].mean() - c_arr[pack.video[te] == v].mean())
                                   for v in sorted(set(pack.video[te]))}}
    results["comparisons_vs_center"] = summary
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("[s1b] comparisons:", json.dumps(summary, indent=1), flush=True)
    print(f"[s1b] ALL DONE saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
