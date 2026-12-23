#!/usr/bin/env python3
"""S0 feasibility diagnostic: temporal self-supervised degradation probe (UVMulti).

Question
--------
Can a visual encoder trained with *temporal* self-supervision (time-contrastive
InfoNCE on adjacent raw frames) learn single-frame features that predict
per-frame degradation attributes better than (a) hand-crafted per-frame
colour/gradient statistics and (b) control encoders (random init / same
objective with temporally-far positive pairs)?  Also: can single-frame features
predict a sequence-derived temporal instability attribute at all?

Weights/supervision during encoder training: raw frames only, no enhancement
labels (temporal InfoNCE).  Enhancement labels are used only to build the
probe targets, never to train the temporal encoder.

Data: UVMulti_stage0 (22 videos: 16 train / 3 val / 3 test, 160 frames each,
720x1280 raw + enhanced reference), loaded downsampled to 192x320.
Temporal instability target comes from the aligned triplet cache
(results_E/uvmulti_ext/aligned): masked mean |luma(center)-luma(warped nbr)|.

Outputs: results_E/uvmulti_s0/s0_results.json (+ attrs.npz), summary printed.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ATTR_NAMES = [
    "psnr_raw_enh", "res_luma_rms", "luma_gain_log", "contrast_log",
    "op_rg_shift", "op_yb_shift", "sat_log", "grad_log", "dark_diff",
    "res_r_mean", "res_g_mean", "res_b_mean", "temporal_instability",
]
STATIC_ATTRS = ATTR_NAMES[:12]
KEY_ATTRS = ["psnr_raw_enh", "res_luma_rms", "luma_gain_log", "contrast_log",
             "dark_diff", "temporal_instability"]
H, W = 192, 320


# ----------------------------------------------------------------------------
# data loading
# ----------------------------------------------------------------------------
def _load_pair(root: Path, raw_rel: str, gt_rel: str):
    r = cv2.imread(str(root / raw_rel), cv2.IMREAD_COLOR)
    e = cv2.imread(str(root / gt_rel), cv2.IMREAD_COLOR)
    if r is None or e is None:
        raise FileNotFoundError(raw_rel)
    r = cv2.cvtColor(cv2.resize(r, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    e = cv2.cvtColor(cv2.resize(e, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    return r, e


def build_frame_list(root: Path):
    rows = list(csv.DictReader(open(root / "manifest.csv", encoding="utf-8")))
    frames = []
    for r in rows:
        sp, v = r["split"], r["video"]
        seq = sorted(p.name for p in (root / sp / v / "sequence").glob("*.jpg"))
        enh = sorted(p.name for p in (root / sp / v / "sequence_enh").glob("*.jpg"))
        assert seq == enh and len(seq) == 160, (sp, v, len(seq))
        for t, fn in enumerate(seq):
            frames.append({"split": sp, "video": v, "t": t,
                           "raw": f"{sp}/{v}/sequence/{fn}",
                           "gt": f"{sp}/{v}/sequence_enh/{fn}"})
    return frames


def _extract_one(args):
    root, raw_rel, gt_rel = args
    return _load_pair(Path(root), raw_rel, gt_rel)


def load_lowres(args):
    root = args.data
    frames = build_frame_list(root)
    N = len(frames)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.load_workers) as ex:
        out = list(ex.map(_extract_one, [(str(root), f["raw"], f["gt"]) for f in frames]))
    raw = np.stack([o[0] for o in out], 0).astype(np.uint8).transpose(0, 3, 1, 2)
    enh = np.stack([o[1] for o in out], 0).astype(np.uint8).transpose(0, 3, 1, 2)
    del out
    print(f"[s0] loaded {N} frames {raw.shape} in {time.time()-t0:.1f}s", flush=True)
    return frames, raw, enh


# ----------------------------------------------------------------------------
# degradation attributes + hand-crafted colour statistics
# ----------------------------------------------------------------------------
def _luma(x):
    return 0.299 * x[..., 0, :, :] + 0.587 * x[..., 1, :, :] + 0.114 * x[..., 2, :, :]


def compute_attrs(raw_u8, enh_u8):
    r = raw_u8.astype(np.float32) / 255.0
    e = enh_u8.astype(np.float32) / 255.0
    N = r.shape[0]
    eps = 1e-6
    lr, le = _luma(r), _luma(e)
    mse = ((r - e) ** 2).mean(axis=(1, 2, 3))
    psnr = 10.0 * np.log10(1.0 / np.maximum(mse, 1e-10))
    res = e - r
    res_luma = res.mean(1) * 0.299 + res.mean(1) * 0.587 + res.mean(1) * 0.114
    # luma residual RMS (per-frame residual luminance, not channel-mean)
    res_luma_rms = np.sqrt(((le - lr) ** 2).mean(axis=(1, 2)))
    luma_gain = np.log((le.mean(axis=(1, 2)) + eps) / (lr.mean(axis=(1, 2)) + eps))
    contrast = np.log((le.std(axis=(1, 2)) + eps) / (lr.std(axis=(1, 2)) + eps))
    def op(rr, ee):
        rr_m = rr.mean(axis=(2, 3)); ee_m = ee.mean(axis=(2, 3))
        rg = (ee_m[:, 0] - ee_m[:, 1]) - (rr_m[:, 0] - rr_m[:, 1])
        yb = (0.5 * (ee_m[:, 0] + ee_m[:, 1]) - ee_m[:, 2]) - (0.5 * (rr_m[:, 0] + rr_m[:, 1]) - rr_m[:, 2])
        return rg, yb
    op_rg, op_yb = op(r, e)
    sat_r = (r.max(1) - r.min(1)) / (r.max(1) + eps)
    sat_e = (e.max(1) - e.min(1)) / (e.max(1) + eps)
    sat_log = np.log((sat_e.mean(axis=(1, 2)) + eps) / (sat_r.mean(axis=(1, 2)) + eps))
    def grad(x):
        gx = np.abs(np.diff(x, axis=1))      # (B,H-1,W)
        gy = np.abs(np.diff(x, axis=2))      # (B,H,W-1)
        return (gx[:, :, :-1].mean(axis=(1, 2)) + gy[:, :-1, :].mean(axis=(1, 2))) * 0.5
    grad_log = np.log((grad(le) + eps) / (grad(lr) + eps))
    dark_r = r.min(1).mean(axis=(1, 2))
    dark_e = e.min(1).mean(axis=(1, 2))
    dark_diff = dark_r - dark_e
    res_mean = res.mean(axis=(2, 3))
    cols = [psnr, res_luma_rms, luma_gain, contrast, op_rg, op_yb, sat_log,
            grad_log, dark_diff, res_mean[:, 0], res_mean[:, 1], res_mean[:, 2]]
    A = np.stack(cols, 1).astype(np.float64)
    return A, res_luma


def color_features(raw_u8):
    x = raw_u8.astype(np.float32) / 255.0
    N = x.shape[0]
    eps = 1e-6
    l = _luma(x)
    feats = []
    # RGB stats (scalar columns)
    xm0 = x.mean(axis=(2, 3)); xs0 = x.std(axis=(2, 3))
    feats += [xm0[:, j] for j in range(3)] + [xs0[:, j] for j in range(3)]
    # luma stats / percentiles
    feats += [l.mean(axis=(1, 2)), l.std(axis=(1, 2))]
    for q in (10, 50, 90):
        feats.append(np.percentile(l.reshape(N, -1), q, axis=1))
    # saturation
    sat = (x.max(1) - x.min(1)) / (x.max(1) + eps)
    feats += [sat.mean(axis=(1, 2)), sat.std(axis=(1, 2))]
    # opponent means
    xm = x.mean(axis=(2, 3))
    feats += [xm[:, 0] - xm[:, 1], 0.5 * (xm[:, 0] + xm[:, 1]) - xm[:, 2]]
    # gray-world deviations
    feats += [np.log((xm[:, 0] + eps) / (xm[:, 1] + eps)), np.log((xm[:, 2] + eps) / (xm[:, 1] + eps))]
    # dark channel
    dark = x.min(1)
    feats += [dark.mean(axis=(1, 2)), dark.std(axis=(1, 2))]
    # gradients
    gx = np.abs(np.diff(l, axis=1)); gy = np.abs(np.diff(l, axis=2))
    gmag = gx[:, :, :-1] + gy[:, :-1, :]
    feats += [gmag.mean(axis=(1, 2)), gmag.std(axis=(1, 2)),
              np.percentile(gmag.reshape(N, -1), 90, axis=1)]
    # laplacian variance (approx via second differences)
    lap = np.abs(np.diff(l, n=2, axis=1))[:, :, :].mean(axis=(1, 2)) + np.abs(np.diff(l, n=2, axis=2)).mean(axis=(1, 2))
    feats.append(lap)
    # luma histogram entropy (32 bins) and clipping
    hist = np.stack([np.histogram(l[i], bins=32, range=(0, 1), density=False)[0] for i in range(N)], 0).astype(np.float32)
    p = hist / np.maximum(hist.sum(1, keepdims=True), 1)
    ent = -(p * np.log(p + 1e-12)).sum(1)
    feats.append(ent)
    feats += [(l < 0.02).mean(axis=(1, 2)), (l > 0.98).mean(axis=(1, 2))]
    return np.stack(feats, 1).astype(np.float64)


def compute_temporal_instability(args, frames):
    """masked mean |luma(center)-luma(warped neighbour)| from aligned cache."""
    aligned = args.aligned
    meta = json.loads((aligned / "aligned_meta.json").read_text())
    triplets = json.loads((aligned / "triplets.json").read_text())
    N = len(frames)
    out = np.full(N, np.nan, dtype=np.float64)
    cache_p = args.out / "instability.npy"
    if cache_p.exists():
        arr = np.load(cache_p)
        if arr.shape == (N,):
            print("[s0] instability cache hit", flush=True)
            return arr
    if not (aligned / "center_raw.npy").exists():
        print("[s0] aligned cache missing; temporal_instability NaN", flush=True)
        return out
    c_mm = np.load(aligned / "center_raw.npy", mmap_mode="r")
    p_mm = np.load(aligned / "prev_raw.npy", mmap_mode="r")
    n_mm = np.load(aligned / "next_raw.npy", mmap_mode="r")
    mp_mm = np.load(aligned / "mask_prev.npy", mmap_mode="r")
    mn_mm = np.load(aligned / "mask_next.npy", mmap_mode="r")
    t0 = time.time()
    chunk = 32
    for s in range(0, len(triplets), chunk):
        e = min(s + chunk, len(triplets))
        ts = triplets[s:e]
        idx = np.array([t["center_idx"] for t in ts], dtype=np.int64)
        c = c_mm[s:e].astype(np.float32) / 255.0
        p = p_mm[s:e].astype(np.float32) / 255.0
        n = n_mm[s:e].astype(np.float32) / 255.0
        mp = (mp_mm[s:e] > 127).astype(np.float32)
        mn = (mn_mm[s:e] > 127).astype(np.float32)
        lc = _luma(c); lp = _luma(p); ln = _luma(n)
        dp = (np.abs(lc - lp) * mp).sum(axis=(1, 2)) / np.maximum(mp.sum(axis=(1, 2)), 1.0)
        dn = (np.abs(lc - ln) * mn).sum(axis=(1, 2)) / np.maximum(mn.sum(axis=(1, 2)), 1.0)
        out[idx] = 0.5 * (dp + dn)
        if (s + chunk) % 512 == 0 or e == len(triplets):
            print(f"[s0] instability {e}/{len(triplets)} {time.time()-t0:.0f}s", flush=True)
    np.save(cache_p, out)
    print(f"[s0] instability done {len(triplets)} triplets {time.time()-t0:.0f}s", flush=True)
    return out


# ----------------------------------------------------------------------------
# encoder / training
# ----------------------------------------------------------------------------
class Encoder(nn.Module):
    def __init__(self, width=32, out_dim=256):
        super().__init__()
        c = width
        chs = [3, c, 2 * c, 3 * c, 4 * c, 6 * c, 8 * c]
        layers = []
        for i in range(len(chs) - 1):
            layers += [nn.Conv2d(chs[i], chs[i + 1], 3, 2, 1, bias=False),
                       nn.GroupNorm(8 if chs[i + 1] % 8 == 0 else 1, chs[i + 1]),
                       nn.SiLU(inplace=True)]
        self.body = nn.Sequential(*layers)
        self.proj = nn.Sequential(nn.Linear(chs[-1], out_dim), nn.SiLU(inplace=True),
                                  nn.Linear(out_dim, out_dim))
        self.out_dim = chs[-1]

    def forward(self, x, project=False):
        f = self.body(x)
        f = f.mean(axis=(2, 3))
        return self.proj(f) if project else f


def _crop_batch(raw_u8, idx, rng, crop_h=160, crop_w=256, shared=None):
    """random crop from low-res arrays; returns float32 (B,3,crop_h,crop_w).
    If shared=(y,x,flip) is given, use those coordinates (for positive pairs)."""
    H0, W0 = raw_u8.shape[2], raw_u8.shape[3]
    if shared is None:
        y = int(rng.integers(0, H0 - crop_h + 1))
        x = int(rng.integers(0, W0 - crop_w + 1))
        flip = rng.random() < 0.5
        shared = (y, x, flip)
    y, x, flip = shared
    arr = raw_u8[idx, :, y:y + crop_h, x:x + crop_w].astype(np.float32) / 255.0
    if flip:
        arr = arr[:, :, :, ::-1]
    return np.ascontiguousarray(arr), shared


def train_infonce(args, frames, raw_lr, seed, mode):
    """mode: 'time' (dt=1) or 'shuf' (same-video |dt|>=40)."""
    torch.manual_seed(seed); np.random.seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device(args.device)
    model = Encoder(args.width).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.ss_lr, weight_decay=1e-4)
    train_frames = np.array([i for i, f in enumerate(frames) if f["split"] == "train"])
    by_video = {}
    for i in train_frames:
        by_video.setdefault(frames[i]["video"], []).append(i)
    vids = sorted(by_video)
    vid_idx = [np.array(by_video[v]) for v in vids]
    Bp = args.pairs_batch
    t0 = time.time()
    losses = []
    model.train()
    for ep in range(1, args.ss_epochs + 1):
        tot = 0.0; n = 0
        for _ in range(args.steps_per_epoch):
            vsel = rng.integers(0, len(vid_idx), Bp)
            a_idx, b_idx = [], []
            for vi in vsel:
                idc = vid_idx[vi]
                if mode == "time":
                    j = rng.integers(0, len(idc) - 1)
                    a_idx.append(idc[j]); b_idx.append(idc[j + 1])
                else:
                    j1 = rng.integers(0, len(idc)); j2 = rng.integers(0, len(idc))
                    while abs(j1 - j2) < 40:
                        j2 = rng.integers(0, len(idc))
                    a_idx.append(idc[j1]); b_idx.append(idc[j2])
            a, shared = _crop_batch(raw_lr, a_idx, rng)
            b, _ = _crop_batch(raw_lr, b_idx, rng, shared=shared)
            x = torch.from_numpy(np.concatenate([a, b], 0)).to(device)
            z = F.normalize(model(x, project=True), dim=1)
            logits = z @ z.t() / args.temp
            targets = torch.cat([torch.arange(Bp, 2 * Bp), torch.arange(0, Bp)]).to(device)
            loss = F.cross_entropy(logits, targets)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            tot += float(loss.item()); n += 1
        losses.append(tot / max(n, 1))
        if ep % 10 == 0 or ep == args.ss_epochs:
            print(f"[s0] infonce {mode} s{seed} ep{ep}/{args.ss_epochs} loss={losses[-1]:.4f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    model.eval()
    return model, losses


def train_supervised(args, frames, raw_lr, attrs_std, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device(args.device)
    enc = Encoder(args.width).to(device)
    head = nn.Linear(enc.out_dim, len(STATIC_ATTRS)).to(device)
    params = list(enc.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=args.sup_lr, weight_decay=1e-4)
    train_idx = np.array([i for i, f in enumerate(frames) if f["split"] == "train"])
    Y = torch.from_numpy(attrs_std.astype(np.float32)).to(device)
    t0 = time.time()
    for ep in range(1, args.sup_epochs + 1):
        tot = 0.0; n = 0
        perm = rng.permutation(train_idx)
        for s in range(0, len(perm) - 63, 64):
            sel = perm[s:s + 64]
            xb, _ = _crop_batch(raw_lr, sel, rng)
            x = torch.from_numpy(xb).to(device)
            pred = head(enc(x))
            loss = F.mse_loss(pred, Y[torch.from_numpy(sel).to(device)])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            tot += float(loss.item()); n += 1
        if ep % 10 == 0 or ep == args.sup_epochs:
            print(f"[s0] sup s{seed} ep{ep}/{args.sup_epochs} mse={tot/max(n,1):.4f} ({time.time()-t0:.0f}s)", flush=True)
    enc.eval(); head.eval()
    return enc, head


@torch.inference_mode()
def extract_features(model, raw_lr, device, batch=32, crop=(16, 32, 160, 256)):
    y, x, h, w = crop
    N = raw_lr.shape[0]
    feats = np.zeros((N, model.out_dim), dtype=np.float32)
    for s in range(0, N, batch):
        e = min(s + batch, N)
        xb = raw_lr[s:e, :, y:y + h, x:x + w].astype(np.float32) / 255.0
        t = torch.from_numpy(np.ascontiguousarray(xb)).to(device)
        feats[s:e] = model(t, project=False).float().cpu().numpy()
    return feats


# ----------------------------------------------------------------------------
# ridge probe
# ----------------------------------------------------------------------------
def r2_score(y, p):
    ss_res = ((y - p) ** 2).sum()
    ss_tot = ((y - y.mean()) ** 2).sum()
    return float(1.0 - ss_res / max(ss_tot, 1e-12))


def ridge_eval(X, Y, split, alpha_grid):
    """X (N,D) features, Y (N,K) targets with NaN allowed; returns per-attr metrics."""
    N, K = Y.shape
    tr = split == "train"; va = split == "val"; te = split == "test"
    Xtr, Xva, Xte = X[tr], X[va], X[te]
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr = (Xtr - mu) / sd; Xva = (Xva - mu) / sd; Xte = (Xte - mu) / sd
    Xtr1 = np.concatenate([Xtr, np.ones((len(Xtr), 1))], 1)
    Xva1 = np.concatenate([Xva, np.ones((len(Xva), 1))], 1)
    Xte1 = np.concatenate([Xte, np.ones((len(Xte), 1))], 1)
    Gtr = Xtr1.T @ Xtr1
    out = {}
    for k, name in enumerate(ATTR_NAMES):
        y = Y[:, k]
        ok_tr = tr & ~np.isnan(y); ok_va = va & ~np.isnan(y); ok_te = te & ~np.isnan(y)
        if ok_tr.sum() < 50 or ok_ve(ok_va) < 10 or ok_te.sum() < 10:
            out[name] = {"test_r2": None, "val_r2": None, "test_mae": None, "n_test": int(ok_te.sum())}
            continue
        ytr = y[ok_tr]; yva = y[ok_va]; yte = y[ok_te]
        Xt = (X[ok_tr] - mu) / sd; Xv = (X[ok_va] - mu) / sd; Xe = (X[ok_te] - mu) / sd
        Xt1 = np.concatenate([Xt, np.ones((len(Xt), 1))], 1)
        Xv1 = np.concatenate([Xv, np.ones((len(Xv), 1))], 1)
        Xe1 = np.concatenate([Xe, np.ones((len(Xe), 1))], 1)
        G = Xt1.T @ Xt1
        best = (-1e9, None, None)
        for a in alpha_grid:
            w = np.linalg.solve(G + a * np.eye(G.shape[0]), Xt1.T @ ytr)
            pv = Xv1 @ w
            r2v = r2_score(yva, pv)
            if r2v > best[0]:
                best = (r2v, w, a)
        w = best[1]
        pv = Xv1 @ w; pe = Xe1 @ w
        out[name] = {"test_r2": r2_score(yte, pe), "val_r2": r2_score(yva, pv),
                     "test_mae": float(np.abs(yte - pe).mean()),
                     "test_mae_norm": float(np.abs(yte - pe).mean() / (ytr.std() + 1e-9)),
                     "n_test": int(ok_te.sum()), "alpha": float(best[2])}
    return out


def ok_ve(mask):
    return int(mask.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("/project/liuziang/datasets/UVMulti_stage0"))
    ap.add_argument("--aligned", type=Path,
                    default=Path("/project/liuziang/ARC-Depth/phys_head/results_E/uvmulti_ext/aligned"))
    ap.add_argument("--out", type=Path,
                    default=Path("/project/liuziang/ARC-Depth/phys_head/results_E/uvmulti_s0"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--load-workers", type=int, default=8)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--temp", type=float, default=0.1)
    ap.add_argument("--ss-lr", type=float, default=3e-4)
    ap.add_argument("--ss-epochs", type=int, default=40)
    ap.add_argument("--steps-per-epoch", type=int, default=20)
    ap.add_argument("--pairs-batch", type=int, default=64)
    ap.add_argument("--sup-epochs", type=int, default=30)
    ap.add_argument("--sup-lr", type=float, default=3e-4)
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--sup-seeds", default="42,43")
    ap.add_argument("--skip-instability", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(8)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    frames, raw_lr, enh_lr = load_lowres(args)
    split = np.array([f["split"] for f in frames])
    video = np.array([f["video"] for f in frames])
    tt = np.array([f["t"] for f in frames])

    A, _ = compute_attrs(raw_lr, enh_lr)
    if args.skip_instability:
        instab = np.full(len(frames), np.nan)
    else:
        instab = compute_temporal_instability(args, frames)
    Y = np.concatenate([A, instab[:, None]], 1)
    np.savez_compressed(args.out / "attrs.npz", targets=Y.astype(np.float32),
                        names=np.array(ATTR_NAMES), split=split, video=video, t=tt)
    C = color_features(raw_lr)
    print(f"[s0] attrs {Y.shape} color_feats {C.shape} nan_instab={int(np.isnan(instab).sum())}", flush=True)

    def standardize(y):
        m = np.nanmean(y[split == 'train'], 0)
        s = np.nanstd(y[split == 'train'], 0) + 1e-6
        return ((y - m) / s).astype(np.float32), m, s
    A_std, A_mu, A_sd = standardize(A)
    A_std = np.nan_to_num(A_std, nan=0.0)

    seeds = [int(s) for s in args.seeds.split(",")]
    sup_seeds = [int(s) for s in args.sup_seeds.split(",")]
    alpha_grid = [1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0]
    cfg = {"data": str(args.data), "aligned": str(args.aligned), "lowres": [H, W],
           "encoder_width": args.width, "ss_lr": args.ss_lr, "ss_epochs": args.ss_epochs,
           "steps_per_epoch": args.steps_per_epoch, "pairs_batch": args.pairs_batch,
           "temp": args.temp, "sup_epochs": args.sup_epochs, "sup_lr": args.sup_lr,
           "seeds": [int(x) for x in args.seeds.split(",")],
           "sup_seeds": [int(x) for x in args.sup_seeds.split(",")],
           "probe_crop": [16, 32, 160, 256], "ridge_alphas": [1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0]}
    results = {"config": cfg, "attr_names": ATTR_NAMES, "key_attrs": KEY_ATTRS,
               "methods": {}, "attrs": {}}

    # hand-crafted baseline
    results["methods"]["color_stats"] = ridge_eval(C, Y, split, alpha_grid)
    # random-init encoder
    torch.manual_seed(42)
    m_rand = Encoder(args.width).to(device).eval()
    F_rand = extract_features(m_rand, raw_lr, device)
    results["methods"]["enc_rand"] = ridge_eval(F_rand, Y, split, alpha_grid)
    print("[s0] probes: color_stats and enc_rand done", flush=True)

    feats_time, feats_shuf = [], []
    for mode in ["time", "shuf"]:
        for sd in seeds:
            m, losses = train_infonce(args, frames, raw_lr, sd, mode)
            F = extract_features(m, raw_lr, device)
            (feats_time if mode == "time" else feats_shuf).append(F)
            key = f"enc_{mode}_s{sd}"
            results["methods"][key] = ridge_eval(F, Y, split, alpha_grid)
            results[key + "_loss"] = losses
            print(f"[s0] probe {key} done ({time.time()-t0:.0f}s)", flush=True)
            del m

    def avg_feats(fs):
        return np.mean([f.astype(np.float64) for f in fs], 0)
    Ft = avg_feats(feats_time); Fs = avg_feats(feats_shuf)
    results["methods"]["enc_time_mean"] = ridge_eval(Ft, Y, split, alpha_grid)
    results["methods"]["enc_shuf_mean"] = ridge_eval(Fs, Y, split, alpha_grid)
    # incremental: color + time
    results["methods"]["color+time_mean"] = ridge_eval(np.concatenate([C, Ft], 1), Y, split, alpha_grid)
    # supervised single-frame reference
    sup_feats = []
    for sd in sup_seeds:
        enc, head = train_supervised(args, frames, raw_lr, A_std, sd)
        F = extract_features(enc, raw_lr, device)
        sup_feats.append(F)
        results["methods"][f"enc_sup_s{sd}"] = ridge_eval(F, Y, split, alpha_grid)
        print(f"[s0] probe enc_sup_s{sd} done ({time.time()-t0:.0f}s)", flush=True)
        del enc, head
    Fsup = avg_feats(sup_feats)
    results["methods"]["enc_sup_mean"] = ridge_eval(Fsup, Y, split, alpha_grid)

    # save features for potential S1 reuse (small)
    np.savez_compressed(args.out / "features.npz", color=C.astype(np.float32),
                        enc_rand=F_rand.astype(np.float32),
                        enc_time=Ft.astype(np.float32), enc_shuf=Fs.astype(np.float32),
                        enc_sup=Fsup.astype(np.float32),
                        split=split, video=video, t=tt)

    # aggregate summary + gate
    def macro(method, attr_list, split_key="test_r2"):
        vals = [results["methods"][method][a][split_key] for a in attr_list
                if results["methods"][method].get(a, {}).get(split_key) is not None]
        return float(np.mean(vals)) if vals else float("nan")
    summary = {}
    for m in results["methods"]:
        summary[m] = {
            "macro_r2_static_test": macro(m, STATIC_ATTRS),
            "macro_r2_static_val": macro(m, STATIC_ATTRS, "val_r2"),
            "macro_r2_key_test": macro(m, KEY_ATTRS),
            "r2_instab_test": results["methods"][m].get("temporal_instability", {}).get("test_r2"),
            "r2_psnr_test": results["methods"][m].get("psnr_raw_enh", {}).get("test_r2"),
        }
    results["summary"] = summary
    base = summary["color_stats"]["macro_r2_static_test"]
    best_time = summary["enc_time_mean"]["macro_r2_static_test"]
    best_shuf = summary["enc_shuf_mean"]["macro_r2_static_test"]
    sup_ref = summary["enc_sup_mean"]["macro_r2_static_test"]
    inc = summary["color+time_mean"]["macro_r2_static_test"]
    gate = {
        "color_macro_r2": base,
        "time_macro_r2": best_time,
        "shuf_macro_r2": best_shuf,
        "sup_macro_r2": sup_ref,
        "color+time_macro_r2": inc,
        "time_minus_color": best_time - base,
        "time_minus_shuf": best_time - best_shuf,
        "incremental_over_color": inc - base,
        "pass_criteria": "time - color >= 0.10 AND time - shuf >= 0.05 AND color+time - color >= 0.05 AND sup macro R2 >= 0.50",
        "pass": bool((best_time - base) >= 0.10 and (best_time - best_shuf) >= 0.05
                     and (inc - base) >= 0.05 and sup_ref >= 0.50),
    }
    results["gate"] = gate
    results["seconds"] = round(time.time() - t0, 1)
    (args.out / "s0_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("[s0] SUMMARY")
    print(json.dumps({"summary": summary, "gate": gate}, indent=1))
    print(f"[s0] ALL DONE {time.time()-t0:.0f}s -> {args.out/'s0_results.json'}", flush=True)


if __name__ == "__main__":
    main()
