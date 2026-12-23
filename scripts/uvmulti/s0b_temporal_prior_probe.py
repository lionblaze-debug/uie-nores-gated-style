#!/usr/bin/env python3
"""S0b: second-chance temporal-prior probe + existing NORES degradation head (U).

Changes vs S0:
- Dataset expanded to 48 train videos (+ 3 val / 3 test = 54 videos, 8640 frames).
- Adds frozen NORES degradation-head features U (deg_stem -> deg_ssm, 48ch map,
  mean+std pooled = 96-d) as a single-frame feature set, and evaluates
  combinations U+color, U+color+time, U+time.
- temporal_instability is recomputed at low resolution (96x160 Farneback flow,
  masked luma neighbour diff) for all videos (no full-res aligned cache needed).
- Adds rank (Spearman) metrics alongside R^2; reports well-conditioned subset.
- Longer InfoNCE training (1200 steps/run) on 7680 train frames.

Encoders train on raw frames only (temporal InfoNCE), no enhancement labels.
"""
from __future__ import annotations

import argparse
import csv
import json
import tarfile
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
WELL_ATTRS = ["psnr_raw_enh", "luma_gain_log", "contrast_log", "op_rg_shift",
              "op_yb_shift", "sat_log", "dark_diff", "res_r_mean"]
KEY_ATTRS = ["psnr_raw_enh", "res_luma_rms", "luma_gain_log", "contrast_log",
             "dark_diff", "temporal_instability"]
H, W = 192, 320


# ----------------------------------------------------------------------------
# loading
# ----------------------------------------------------------------------------
def build_frame_list(root: Path, manifest: Path | None = None):
    mp = manifest or (root / "manifest.csv")
    rows = list(csv.DictReader(open(mp, encoding="utf-8")))
    frames = []
    for r in rows:
        sp, v = r["split"], r["video"]
        st, en, n = int(r["src_frame_start"]), int(r["src_frame_end"]), int(r["n_frames"])
        for k in range(n):
            fn = f"{st + k:05d}.jpg"
            frames.append({"split": sp, "video": v, "t": k,
                           "raw": f"{sp}/{v}/sequence/{fn}",
                           "gt": f"{sp}/{v}/sequence_enh/{fn}"})
    return frames


def _decode_resize(buf):
    img = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("decode failed")
    return cv2.cvtColor(cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


def load_lowres(args):
    frames = build_frame_list(args.data, args.manifest)
    N = len(frames)
    t0 = time.time()
    tf = None; idx = None
    if args.tar_extra and args.tar_extra.exists():
        tf = tarfile.open(args.tar_extra, "r")
        idx = {m.name: m for m in tf.getmembers() if m.isfile()}
    raw = np.empty((N, 3, H, W), dtype=np.uint8)
    enh = np.empty((N, 3, H, W), dtype=np.uint8)
    n_local = n_tar = 0
    for i, f in enumerate(frames):
        rp = args.data / f["raw"]; ep = args.data / f["gt"]
        if rp.exists() and ep.exists():
            rb = rp.read_bytes(); eb = ep.read_bytes(); n_local += 1
        elif tf is not None:
            m1 = idx.get("./" + f["raw"]); m2 = idx.get("./" + f["gt"])
            if m1 is None or m2 is None:
                raise FileNotFoundError(f["raw"])
            rb = tf.extractfile(m1).read(); eb = tf.extractfile(m2).read(); n_tar += 1
        else:
            raise FileNotFoundError(f["raw"])
        raw[i] = _decode_resize(rb).transpose(2, 0, 1)
        enh[i] = _decode_resize(eb).transpose(2, 0, 1)
        if (i + 1) % 2000 == 0 or i + 1 == N:
            print(f"  [s0b] load {i+1}/{N} local={n_local} tar={n_tar} {time.time()-t0:.0f}s", flush=True)
    if tf is not None:
        tf.close()
    print(f"[s0b] loaded {N} frames {raw.shape} in {time.time()-t0:.1f}s", flush=True)
    return frames, raw, enh


# ----------------------------------------------------------------------------
# attributes + hand-crafted colour stats
# ----------------------------------------------------------------------------
def _luma(x):
    return 0.299 * x[..., 0, :, :] + 0.587 * x[..., 1, :, :] + 0.114 * x[..., 2, :, :]


def compute_attrs(raw_u8, enh_u8):
    r = raw_u8.astype(np.float32) / 255.0
    e = enh_u8.astype(np.float32) / 255.0
    eps = 1e-6
    lr, le = _luma(r), _luma(e)
    mse = ((r - e) ** 2).mean(axis=(1, 2, 3))
    psnr = 10.0 * np.log10(1.0 / np.maximum(mse, 1e-10))
    res = e - r
    res_luma_rms = np.sqrt(((le - lr) ** 2).mean(axis=(1, 2)))
    luma_gain = np.log((le.mean(axis=(1, 2)) + eps) / (lr.mean(axis=(1, 2)) + eps))
    contrast = np.log((le.std(axis=(1, 2)) + eps) / (lr.std(axis=(1, 2)) + eps))
    rm = r.mean(axis=(2, 3)); em = e.mean(axis=(2, 3))
    op_rg = (em[:, 0] - em[:, 1]) - (rm[:, 0] - rm[:, 1])
    op_yb = (0.5 * (em[:, 0] + em[:, 1]) - em[:, 2]) - (0.5 * (rm[:, 0] + rm[:, 1]) - rm[:, 2])
    sat_r = (r.max(1) - r.min(1)) / (r.max(1) + eps)
    sat_e = (e.max(1) - e.min(1)) / (e.max(1) + eps)
    sat_log = np.log((sat_e.mean(axis=(1, 2)) + eps) / (sat_r.mean(axis=(1, 2)) + eps))
    def grad(x):
        gx = np.abs(np.diff(x, axis=1)); gy = np.abs(np.diff(x, axis=2))
        return (gx[:, :, :-1].mean(axis=(1, 2)) + gy[:, :-1, :].mean(axis=(1, 2))) * 0.5
    grad_log = np.log((grad(le) + eps) / (grad(lr) + eps))
    dark_diff = r.min(1).mean(axis=(1, 2)) - e.min(1).mean(axis=(1, 2))
    res_mean = res.mean(axis=(2, 3))
    cols = [psnr, res_luma_rms, luma_gain, contrast, op_rg, op_yb, sat_log,
            grad_log, dark_diff, res_mean[:, 0], res_mean[:, 1], res_mean[:, 2]]
    return np.stack(cols, 1).astype(np.float64)


def color_features(raw_u8):
    x = raw_u8.astype(np.float32) / 255.0
    N = x.shape[0]; eps = 1e-6
    l = _luma(x)
    feats = []
    xm0 = x.mean(axis=(2, 3)); xs0 = x.std(axis=(2, 3))
    feats += [xm0[:, j] for j in range(3)] + [xs0[:, j] for j in range(3)]
    feats += [l.mean(axis=(1, 2)), l.std(axis=(1, 2))]
    for q in (10, 50, 90):
        feats.append(np.percentile(l.reshape(N, -1), q, axis=1))
    sat = (x.max(1) - x.min(1)) / (x.max(1) + eps)
    feats += [sat.mean(axis=(1, 2)), sat.std(axis=(1, 2))]
    xm = x.mean(axis=(2, 3))
    feats += [xm[:, 0] - xm[:, 1], 0.5 * (xm[:, 0] + xm[:, 1]) - xm[:, 2]]
    feats += [np.log((xm[:, 0] + eps) / (xm[:, 1] + eps)), np.log((xm[:, 2] + eps) / (xm[:, 1] + eps))]
    dark = x.min(1)
    feats += [dark.mean(axis=(1, 2)), dark.std(axis=(1, 2))]
    gx = np.abs(np.diff(l, axis=1)); gy = np.abs(np.diff(l, axis=2))
    gmag = gx[:, :, :-1] + gy[:, :-1, :]
    feats += [gmag.mean(axis=(1, 2)), gmag.std(axis=(1, 2)),
              np.percentile(gmag.reshape(N, -1), 90, axis=1)]
    lap = np.abs(np.diff(l, n=2, axis=1)).mean(axis=(1, 2)) + np.abs(np.diff(l, n=2, axis=2)).mean(axis=(1, 2))
    feats.append(lap)
    # histogram entropy (32 bins) per frame
    ent = np.zeros(N, dtype=np.float64)
    for s in range(0, N, 1024):
        e = min(s + 1024, N)
        for i in range(s, e):
            h, _ = np.histogram(l[i].ravel(), bins=32, range=(0.0, 1.0))
            p = h.astype(np.float32) / max(int(h.sum()), 1)
            ent[i] = -(p * np.log(p + 1e-12)).sum()
    feats.append(ent)
    feats += [(l < 0.02).mean(axis=(1, 2)), (l > 0.98).mean(axis=(1, 2))]
    return np.stack(feats, 1).astype(np.float64)


# ----------------------------------------------------------------------------
# low-res flow temporal instability
# ----------------------------------------------------------------------------
def _gray_half(raw_u8):
    """raw NCHW uint8 -> gray half-res uint8 (N, H/2, W/2)."""
    h, w = raw_u8.shape[2], raw_u8.shape[3]
    out = np.empty((raw_u8.shape[0], h // 2, w // 2), dtype=np.uint8)
    for i in range(raw_u8.shape[0]):
        g = cv2.cvtColor(raw_u8[i].transpose(1, 2, 0), cv2.COLOR_RGB2GRAY)
        out[i] = cv2.resize(g, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    return out


def _flow(a, b):
    return cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 4, 21, 3, 7, 1.5, 0)


def compute_instability_lowres(frames, raw_u8, out_path: Path, workers: int = 8):
    N = len(frames)
    out = np.full(N, np.nan, dtype=np.float64)
    if out_path.exists():
        arr = np.load(out_path)
        if arr.shape == (N,):
            print("[s0b] instability cache hit", flush=True)
            return arr
    t0 = time.time()
    gray = _gray_half(raw_u8)
    gh, gw = gray.shape[1], gray.shape[2]
    yy, xx = np.mgrid[0:gh, 0:gw].astype(np.float32)
    # group frames by contiguous video run
    groups = []
    cur = [0]; last = (frames[0]["split"], frames[0]["video"])
    for i in range(1, N):
        key = (frames[i]["split"], frames[i]["video"])
        if key != last:
            groups.append(cur); cur = []; last = key
        cur.append(i)
    groups.append(cur)

    def process_video(g):
        cv2.setNumThreads(1)
        L = len(g)
        res = np.full(L, np.nan, dtype=np.float64)
        for t in range(1, L - 1):
            ic, ip, inx = g[t], g[t - 1], g[t + 1]
            a = gray[ic]; p = gray[ip]; n = gray[inx]
            fp = _flow(a, p); fn = _flow(a, n)
            bp = _flow(p, a); bn = _flow(n, a)
            def warpdiff(b, f, bf):
                wb = cv2.remap(b.astype(np.float32), xx + f[..., 0], yy + f[..., 1],
                               cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                bx = cv2.remap(bf[..., 0], xx + f[..., 0], yy + f[..., 1], cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                by = cv2.remap(bf[..., 1], xx + f[..., 0], yy + f[..., 1], cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                err = np.sqrt((f[..., 0] + bx) ** 2 + (f[..., 1] + by) ** 2)
                xw = xx + f[..., 0]; yw = yy + f[..., 1]
                valid = (err < 1.5) & (xw >= 0) & (xw < gw - 1) & (yw >= 0) & (yw < gh - 1)
                if valid.sum() < 10:
                    return 0.0
                d = np.abs(a.astype(np.float32) - wb) / 255.0
                return float((d * valid).sum() / valid.sum())
            dp = warpdiff(p, fp, bp)
            dn = warpdiff(n, fn, bn)
            res[t] = 0.5 * (dp + dn)
        return g, res

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for g, res in ex.map(process_video, groups):
            for k, i in enumerate(g):
                out[i] = res[k]
    np.save(out_path, out)
    print(f"[s0b] lowres instability done N={N} {time.time()-t0:.0f}s", flush=True)
    return out


# ----------------------------------------------------------------------------
# NORES degradation head U features
# ----------------------------------------------------------------------------
@torch.inference_mode()
def extract_u_features(ckpt: Path, raw_u8, device, batch: int = 32):
    import xbench
    model, _, _, nparam, _ = xbench.load_model(ckpt, device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    N = raw_u8.shape[0]
    feats = np.zeros((N, 96), dtype=np.float32)
    size = int(model.stem_size)
    t0 = time.time()
    for s in range(0, N, batch):
        e = min(s + batch, N)
        xb = torch.from_numpy(np.ascontiguousarray(raw_u8[s:e].astype(np.float32) / 255.0)).to(device)
        xs = F.interpolate(xb, size=(size, size), mode="bilinear", align_corners=False)
        fs = model.deg_stem(xs)
        if getattr(model, "use_deg", True):
            u = model.deg_norm(model.deg_ssm(fs + model.deg_pos))
        else:
            u = fs
        u = u.float()
        mean = u.mean(dim=(2, 3)); std = u.std(dim=(2, 3), unbiased=False)
        feats[s:e] = torch.cat([mean, std], 1).cpu().numpy()
        if (e % 1024 == 0) or e == N:
            el = time.time() - t0
            print(f"  [s0b] U {e}/{N} {el:.0f}s ({el/e:.3f}s/img)", flush=True)
    del model
    return feats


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
        f = self.body(x).mean(axis=(2, 3))
        return self.proj(f) if project else f


def _crop_batch(raw_u8, idx, rng, crop_h=160, crop_w=256, shared=None):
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
    t0 = time.time(); losses = []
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
            print(f"[s0b] infonce {mode} s{seed} ep{ep}/{args.ss_epochs} loss={losses[-1]:.4f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    model.eval()
    return model, losses


def train_supervised(args, frames, raw_lr, attrs_std, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device(args.device)
    enc = Encoder(args.width).to(device)
    head = nn.Linear(enc.out_dim, len(STATIC_ATTRS)).to(device)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(head.parameters()), lr=args.sup_lr, weight_decay=1e-4)
    train_idx = np.array([i for i, f in enumerate(frames) if f["split"] == "train"])
    Y = torch.from_numpy(attrs_std.astype(np.float32)).to(device)
    t0 = time.time()
    for ep in range(1, args.sup_epochs + 1):
        tot = 0.0; n = 0
        perm = rng.permutation(train_idx)
        for s in range(0, len(perm) - 63, 64):
            sel = perm[s:s + 64]
            xb, _ = _crop_batch(raw_lr, sel, rng)
            pred = head(enc(torch.from_numpy(xb).to(device)))
            loss = F.mse_loss(pred, Y[torch.from_numpy(sel).to(device)])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            tot += float(loss.item()); n += 1
        if ep % 10 == 0 or ep == args.sup_epochs:
            print(f"[s0b] sup s{seed} ep{ep}/{args.sup_epochs} mse={tot/max(n,1):.4f} ({time.time()-t0:.0f}s)", flush=True)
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
        feats[s:e] = model(torch.from_numpy(np.ascontiguousarray(xb)).to(device), project=False).float().cpu().numpy()
    return feats


# ----------------------------------------------------------------------------
# ridge probe + rank metric
# ----------------------------------------------------------------------------
def r2_score(y, p):
    return float(1.0 - ((y - p) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12))


def rank_avg(a):
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=np.float64)
    sa = a[order]
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sa[j + 1] == sa[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def spearman(y, p):
    ry, rp = rank_avg(y), rank_avg(p)
    ry -= ry.mean(); rp -= rp.mean()
    den = np.sqrt((ry ** 2).sum() * (rp ** 2).sum())
    return float((ry * rp).sum() / max(den, 1e-12))


def ridge_eval(X, Y, split, alpha_grid):
    K = Y.shape[1]
    tr = split == "train"; va = split == "val"; te = split == "test"
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    out = {}
    for k, name in enumerate(ATTR_NAMES):
        y = Y[:, k]
        ok_tr = tr & ~np.isnan(y); ok_va = va & ~np.isnan(y); ok_te = te & ~np.isnan(y)
        if ok_tr.sum() < 50 or ok_va.sum() < 10 or ok_te.sum() < 10:
            out[name] = {"test_r2": None, "val_r2": None, "test_mae": None, "test_spearman": None}
            continue
        Xt = (X[ok_tr] - mu) / sd; Xv = (X[ok_va] - mu) / sd; Xe = (X[ok_te] - mu) / sd
        ytr = y[ok_tr]; yva = y[ok_va]; yte = y[ok_te]
        Xt1 = np.concatenate([Xt, np.ones((len(Xt), 1))], 1)
        Xv1 = np.concatenate([Xv, np.ones((len(Xv), 1))], 1)
        Xe1 = np.concatenate([Xe, np.ones((len(Xe), 1))], 1)
        G = Xt1.T @ Xt1
        best = (-1e9, None, None)
        for a in alpha_grid:
            w = np.linalg.solve(G + a * np.eye(G.shape[0]), Xt1.T @ ytr)
            r2v = r2_score(yva, Xv1 @ w)
            if r2v > best[0]:
                best = (r2v, w, a)
        w = best[1]; pe = Xe1 @ w
        out[name] = {"test_r2": r2_score(yte, pe), "val_r2": best[0],
                     "test_mae": float(np.abs(yte - pe).mean()),
                     "test_spearman": spearman(yte, pe),
                     "n_test": int(ok_te.sum()), "alpha": float(best[2])}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("/project/liuziang/datasets/UVMulti_stage0"))
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--tar-extra", type=Path, default=None)
    ap.add_argument("--ckpt", type=Path, default=Path("runs/F_nores/best.pt"))
    ap.add_argument("--out", type=Path, default=Path("/project/liuziang/ARC-Depth/phys_head/results_E/uvmulti_s0b"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--load-workers", type=int, default=8)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--temp", type=float, default=0.1)
    ap.add_argument("--ss-lr", type=float, default=3e-4)
    ap.add_argument("--ss-epochs", type=int, default=30)
    ap.add_argument("--steps-per-epoch", type=int, default=40)
    ap.add_argument("--pairs-batch", type=int, default=64)
    ap.add_argument("--sup-epochs", type=int, default=30)
    ap.add_argument("--sup-lr", type=float, default=3e-4)
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--sup-seeds", default="42,43")
    args = ap.parse_args()
    torch.set_num_threads(8)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    frames, raw_lr, enh_lr = load_lowres(args)
    split = np.array([f["split"] for f in frames])
    video = np.array([f["video"] for f in frames])
    tt = np.array([f["t"] for f in frames])
    print(f"[s0b] splits " + str({s: int((split == s).sum()) for s in ['train', 'val', 'test']})
          + f" videos={len(set(video))}", flush=True)

    A = compute_attrs(raw_lr, enh_lr)
    instab = compute_instability_lowres(frames, raw_lr, args.out / "instability_lowres.npy", args.load_workers)
    Y = np.concatenate([A, instab[:, None]], 1)
    np.savez_compressed(args.out / "attrs.npz", targets=Y.astype(np.float32),
                        names=np.array(ATTR_NAMES), split=split, video=video, t=tt)
    C = color_features(raw_lr)
    print(f"[s0b] attrs {Y.shape} color {C.shape} nan_instab={int(np.isnan(instab).sum())} "
          f"({time.time()-t0:.0f}s)", flush=True)

    U = extract_u_features(args.ckpt, raw_lr, device, batch=32)
    print(f"[s0b] U features {U.shape} ({time.time()-t0:.0f}s)", flush=True)

    def standardize(y):
        m = np.nanmean(y[split == 'train'], 0); s = np.nanstd(y[split == 'train'], 0) + 1e-6
        return np.nan_to_num(((y - m) / s).astype(np.float32), nan=0.0)
    A_std = standardize(A)

    seeds = [int(s) for s in args.seeds.split(",")]
    sup_seeds = [int(s) for s in args.sup_seeds.split(",")]
    alpha_grid = [1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0]
    cfg = {"data": str(args.data), "ckpt": str(args.ckpt), "lowres": [H, W],
           "encoder_width": args.width, "ss_lr": args.ss_lr, "ss_epochs": args.ss_epochs,
           "steps_per_epoch": args.steps_per_epoch, "pairs_batch": args.pairs_batch,
           "temp": args.temp, "sup_epochs": args.sup_epochs, "sup_lr": args.sup_lr,
           "seeds": seeds, "sup_seeds": sup_seeds, "ridge_alphas": alpha_grid,
           "probe_crop": [16, 32, 160, 256]}
    results = {"config": cfg, "attr_names": ATTR_NAMES, "well_attrs": WELL_ATTRS,
               "key_attrs": KEY_ATTRS, "methods": {}}

    results["methods"]["color_stats"] = ridge_eval(C, Y, split, alpha_grid)
    results["methods"]["U_deghead"] = ridge_eval(U, Y, split, alpha_grid)
    results["methods"]["U+color"] = ridge_eval(np.concatenate([U, C], 1), Y, split, alpha_grid)
    print("[s0b] probes color/U/U+color done", flush=True)

    torch.manual_seed(42)
    m_rand = Encoder(args.width).to(device).eval()
    F_rand = extract_features(m_rand, raw_lr, device)
    results["methods"]["enc_rand"] = ridge_eval(F_rand, Y, split, alpha_grid)

    feats_time, feats_shuf = [], []
    for mode in ["time", "shuf"]:
        for sd in seeds:
            m, losses = train_infonce(args, frames, raw_lr, sd, mode)
            F = extract_features(m, raw_lr, device)
            (feats_time if mode == "time" else feats_shuf).append(F)
            key = f"enc_{mode}_s{sd}"
            results["methods"][key] = ridge_eval(F, Y, split, alpha_grid)
            results[key + "_loss"] = losses
            print(f"[s0b] probe {key} done ({time.time()-t0:.0f}s)", flush=True)
            del m
    Ft = np.mean([f.astype(np.float64) for f in feats_time], 0)
    Fs = np.mean([f.astype(np.float64) for f in feats_shuf], 0)
    results["methods"]["enc_time_mean"] = ridge_eval(Ft, Y, split, alpha_grid)
    results["methods"]["enc_shuf_mean"] = ridge_eval(Fs, Y, split, alpha_grid)
    UC = np.concatenate([U, C], 1)
    results["methods"]["color+time_mean"] = ridge_eval(np.concatenate([C, Ft], 1), Y, split, alpha_grid)
    results["methods"]["U+color+time_mean"] = ridge_eval(np.concatenate([UC, Ft], 1), Y, split, alpha_grid)
    results["methods"]["U+color+shuf_mean"] = ridge_eval(np.concatenate([UC, Fs], 1), Y, split, alpha_grid)
    results["methods"]["U+time_mean"] = ridge_eval(np.concatenate([U, Ft], 1), Y, split, alpha_grid)
    print(f"[s0b] combo probes done ({time.time()-t0:.0f}s)", flush=True)

    sup_feats = []
    for sd in sup_seeds:
        enc, head = train_supervised(args, frames, raw_lr, A_std, sd)
        F = extract_features(enc, raw_lr, device)
        sup_feats.append(F)
        results["methods"][f"enc_sup_s{sd}"] = ridge_eval(F, Y, split, alpha_grid)
        print(f"[s0b] probe enc_sup_s{sd} done ({time.time()-t0:.0f}s)", flush=True)
        del enc, head
    Fsup = np.mean([f.astype(np.float64) for f in sup_feats], 0)
    results["methods"]["enc_sup_mean"] = ridge_eval(Fsup, Y, split, alpha_grid)

    np.savez_compressed(args.out / "features.npz", color=C.astype(np.float32),
                        U=U.astype(np.float32), enc_rand=F_rand.astype(np.float32),
                        enc_time=Ft.astype(np.float32), enc_shuf=Fs.astype(np.float32),
                        enc_sup=Fsup.astype(np.float32), split=split, video=video, t=tt)

    def macro(method, attrs, split_key="test_r2"):
        vals = [results["methods"][method][a][split_key] for a in attrs
                if results["methods"][method].get(a, {}).get(split_key) is not None]
        return float(np.mean(vals)) if vals else float("nan")

    summary = {}
    for m in results["methods"]:
        summary[m] = {
            "macro_r2_static_test": macro(m, STATIC_ATTRS, "test_r2"),
            "macro_r2_static_val": macro(m, STATIC_ATTRS, "val_r2"),
            "well8_r2_test": macro(m, WELL_ATTRS, "test_r2"),
            "well8_r2_val": macro(m, WELL_ATTRS, "val_r2"),
            "well8_spearman_test": float(np.mean([results["methods"][m][a].get("test_spearman") or 0.0
                                                    for a in WELL_ATTRS])),
            "instab_r2_test": (results["methods"][m].get("temporal_instability") or {}).get("test_r2"),
            "instab_spearman_test": (results["methods"][m].get("temporal_instability") or {}).get("test_spearman"),
            "psnr_r2_test": (results["methods"][m].get("psnr_raw_enh") or {}).get("test_r2"),
        }
    results["summary"] = summary

    def s(m, k):
        v = summary[m][k]
        return float(v) if v is not None else float("nan")
    well_base = s("color_stats", "well8_r2_test")
    well_deg = s("U+color", "well8_r2_test")
    well_deg_time = s("U+color+time_mean", "well8_r2_test")
    well_time = s("enc_time_mean", "well8_r2_test")
    well_shuf = s("enc_shuf_mean", "well8_r2_test")
    instab_best_m = max(summary, key=lambda m: (summary[m]["instab_spearman_test"] or -9))
    instab_spear = s(instab_best_m, "instab_spearman_test")
    instab_r2_best = s(instab_best_m, "instab_r2_test")
    flags = {
        "temporal_adds_over_deghead": well_deg_time - well_deg,
        "deghead_over_color": well_deg - well_base,
        "time_minus_color": well_time - well_base,
        "time_minus_shuf": well_time - well_shuf,
        "instab_best_method": instab_best_m,
        "instab_best_spearman": instab_spear,
        "instab_best_r2": instab_r2_best,
        "pass_temporal_adds_over_deghead": bool((well_deg_time - well_deg) >= 0.05),
        "pass_temporal_beats_baselines": bool((well_time - well_base) >= 0.10 and (well_time - well_shuf) >= 0.05),
        "pass_instab_predictable": bool(instab_spear >= 0.30),
    }
    flags["any_positive"] = bool(flags["pass_temporal_adds_over_deghead"] or flags["pass_temporal_beats_baselines"] or flags["pass_instab_predictable"])
    results["flags"] = flags
    results["seconds"] = round(time.time() - t0, 1)
    (args.out / "s0b_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("[s0b] SUMMARY")
    print(json.dumps({"summary": summary, "flags": flags}, indent=1))
    print(f"[s0b] ALL DONE {time.time()-t0:.0f}s -> {args.out/'s0b_results.json'}", flush=True)


if __name__ == "__main__":
    main()
