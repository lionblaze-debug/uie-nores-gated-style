"""D1: data audit for target-style ambiguity (no model inference).

For every training pair (x, gt) at 256 centre crop:
  * fit the per-image 12-parameter colour affine gt ~ [x, 1] @ T(4x3)
  * record oracle affine PSNR, input PSNR, gradient-alignment correlation,
    GT clipping fraction and 16x16 input descriptor
Then reports:
  1. per-group/source alignment & clipping overview and suspicious-pair counts
  2. how much of the oracle affine parameter variance is explained by group
     or by source tag, plus k-means cluster composition (is style clustered?)
  3. near-duplicate input pairs: if two inputs are nearly identical, how
     different are their oracle styles (cross-style PSNR gap vs random pairs)?
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parents[1] / "data" / "video131", HERE.parents[1] / "scripts"):
    if str(_p) not in sys.path and Path(_p).exists():
        sys.path.insert(0, str(_p))


def psnr_per_image(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    mse = (a.float() - b.float()).pow(2).mean(dim=(1, 2, 3)).clamp_min(1e-10)
    return -10.0 * torch.log10(mse)


def fit_affine(x: torch.Tensor, gt: torch.Tensor):
    """x, gt [B,3,H,W] -> T [B,4,3] s.t. gt ~ [x,1] @ T; also affine PSNR."""
    b, _, h, w = x.shape
    xf = x.float().flatten(2).transpose(1, 2)                       # B,N,3
    ones = torch.ones(b, xf.shape[1], 1, device=x.device, dtype=x.dtype)
    A = torch.cat([xf, ones], dim=2)                                # B,N,4
    Y = gt.float().flatten(2).transpose(1, 2)                       # B,N,3
    XtX = A.transpose(1, 2) @ A + 1e-4 * torch.eye(4, device=x.device, dtype=x.dtype)
    XtY = A.transpose(1, 2) @ Y
    T = torch.linalg.solve(XtX, XtY)                                # B,4,3
    pred = (A @ T).transpose(1, 2).view(b, 3, h, w).clamp(0.0, 1.0)
    return T, pred


def apply_affine(x: torch.Tensor, T: torch.Tensor) -> torch.Tensor:
    b, _, h, w = x.shape
    xf = x.float().flatten(2).transpose(1, 2)
    ones = torch.ones(b, xf.shape[1], 1, device=x.device, dtype=x.dtype)
    pred = (torch.cat([xf, ones], dim=2) @ T).transpose(1, 2).view(b, 3, h, w)
    return pred.clamp(0.0, 1.0)


def align_corr(x: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """Pearson correlation between luma gradient fields (dx,dy)."""
    def grads(im):
        l = 0.299 * im[:, 0] + 0.587 * im[:, 1] + 0.114 * im[:, 2]
        gx = l[:, :, 1:] - l[:, :, :-1]
        gy = l[:, 1:, :] - l[:, :-1, :]
        gx = gx[:, :-1, :]
        gy = gy[:, :, :-1]
        return torch.cat([gx.flatten(1), gy.flatten(1)], dim=1)
    a = grads(x.float()); b = grads(gt.float())
    a = a - a.mean(dim=1, keepdim=True); b = b - b.mean(dim=1, keepdim=True)
    num = (a * b).sum(dim=1)
    den = a.norm(dim=1) * b.norm(dim=1) + 1e-8
    return num / den


def group_source(name: str):
    from xbench import parse_name
    grp, src, _ = parse_name(name)
    return grp, src


def r2_onehot(Y, labels):
    """R2 of each column of Y explained by one-hot group means (numpy)."""
    ys = Y - Y.mean(0, keepdims=True)
    sst = np.maximum((ys ** 2).sum(0), 1e-12)
    pred = np.zeros_like(ys)
    for lab in np.unique(labels):
        m = labels == lab
        pred[m] = ys[m].mean(0, keepdims=True)
    sse = ((ys - pred) ** 2).sum(0)
    return 1.0 - sse / sst


def kmeans(X, k, seed=0, iters=50):
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    # k-means++ init
    centers = [X[rng.integers(n)]]
    for _ in range(1, k):
        d2 = np.min(((X[:, None, :] - np.array(centers)[None]) ** 2).sum(2), axis=1)
        p = d2 / max(d2.sum(), 1e-12)
        centers.append(X[rng.choice(n, p=p)])
    C = np.array(centers, dtype=np.float64)
    for _ in range(iters):
        d2 = ((X[:, None, :] - C[None]) ** 2).sum(2)
        lab = d2.argmin(1)
        newC = np.stack([X[lab == c].mean(0) if (lab == c).any() else C[c] for c in range(k)])
        if np.allclose(newC, C):
            break
        C = newC
    return lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--near-topk", type=int, default=300)
    args = ap.parse_args()

    from train_enh_gpu import EvalPairs
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    ds = EvalPairs(args.data, args.split, size=args.crop)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    n = len(ds)
    names = list(ds.base.names)
    groups = np.array([group_source(nm)[0] for nm in names])
    sources = np.array([group_source(nm)[1] for nm in names])

    Ts, psnr_in, psnr_aff, corr, clip, feats = [], [], [], [], [], []
    with torch.inference_mode():
        for bi, (x, gt) in enumerate(loader):
            x = x.to(device); gt = gt.to(device)
            T, pred = fit_affine(x, gt)
            Ts.append(T.float().cpu())
            psnr_in.append(psnr_per_image(x, gt).cpu())
            psnr_aff.append(psnr_per_image(pred, gt).cpu())
            corr.append(align_corr(x, gt).cpu())
            clip.append(((gt <= 0.004) | (gt >= 0.996)).float().mean(dim=(1, 2, 3)).cpu())
            f16 = F.interpolate(x.float(), size=(16, 16), mode="bilinear", align_corners=False)
            feats.append((f16.reshape(f16.shape[0], -1) * 255).round().to(torch.int16).cpu())
            if (bi + 1) % 40 == 0:
                print(f"  [audit] {bi+1}/{len(loader)}", flush=True)

    T = torch.cat(Ts).numpy().astype(np.float32)                    # N,4,3
    psnr_in = torch.cat(psnr_in).numpy()
    psnr_aff = torch.cat(psnr_aff).numpy()
    corr = torch.cat(corr).numpy()
    clip = torch.cat(clip).numpy()
    feats = torch.cat(feats).float().numpy() / 255.0                # N,768

    res = {"split": args.split, "n": int(n), "crop": args.crop,
           "counts_group": {g: int((groups == g).sum()) for g in sorted(set(groups))},
           "counts_source": {s: int((sources == s).sum()) for s in sorted(set(sources))}}

    # 1. per-group audit
    per_group = {}
    for g in sorted(set(groups)):
        m = groups == g
        per_group[g] = {
            "n": int(m.sum()),
            "psnr_in_mean": float(psnr_in[m].mean()),
            "psnr_oracle_affine_mean": float(psnr_aff[m].mean()),
            "oracle_gain_mean": float((psnr_aff[m] - psnr_in[m]).mean()),
            "align_corr_mean": float(corr[m].mean()),
            "align_corr_p05": float(np.quantile(corr[m], 0.05)),
            "align_corr_lt_0.2_pct": float((corr[m] < 0.2).mean() * 100),
            "align_corr_lt_0.1_pct": float((corr[m] < 0.1).mean() * 100),
            "gt_clip_mean": float(clip[m].mean()),
            "gt_clip_gt_2pct_pct": float((clip[m] > 0.02).mean() * 100),
        }
    res["per_group"] = per_group
    res["overall"] = {
        "psnr_in_mean": float(psnr_in.mean()),
        "psnr_oracle_affine_mean": float(psnr_aff.mean()),
        "align_corr_mean": float(corr.mean()),
        "align_corr_lt_0.2_pct": float((corr < 0.2).mean() * 100),
        "align_corr_lt_0.1_pct": float((corr < 0.1).mean() * 100),
        "gt_clip_mean": float(clip.mean()),
        "gt_clip_gt_2pct_pct": float((clip > 0.02).mean() * 100),
        "worst_align_examples": [
            {"name": names[i], "corr": float(corr[i]), "psnr_in": float(psnr_in[i]),
             "psnr_aff": float(psnr_aff[i])}
            for i in np.argsort(corr)[:10].tolist()],
        "worst_clip_examples": [
            {"name": names[i], "clip": float(clip[i]), "psnr_in": float(psnr_in[i]),
             "psnr_aff": float(psnr_aff[i])}
            for i in np.argsort(-clip)[:10].tolist()],
    }

    # 2. style structure of oracle affine T
    Tf = T.reshape(n, 12).astype(np.float64)
    Tf_z = (Tf - Tf.mean(0)) / (Tf.std(0) + 1e-9)
    r2_group = r2_onehot(Tf, groups)
    r2_source = r2_onehot(Tf, sources)
    res["affine_variance"] = {
        "r2_group_per_param": [float(v) for v in r2_group],
        "r2_group_mean": float(r2_group.mean()),
        "r2_source_per_param": [float(v) for v in r2_source],
        "r2_source_mean": float(r2_source.mean()),
        "group_mean_params": {g: Tf[groups == g].mean(0).tolist() for g in sorted(set(groups))},
    }
    # k-means clusters (is style clustered by source tag?)
    clusters = {}
    for k in (4, 8):
        lab = kmeans(Tf_z, k, seed=0)
        comp = []
        for c in range(k):
            m = lab == c
            gc = collections.Counter(groups[m]).most_common()
            sc = collections.Counter(sources[m]).most_common()
            comp.append({"n": int(m.sum()),
                         "group": {a: int(b) for a, b in gc},
                         "source_top": {a: int(b) for a, b in sc[:4]}})
        clusters[f"k{k}"] = comp
    res["affine_clusters"] = clusters

    # 3. near-duplicate inputs -> style disagreement
    # use GPU matmul in chunks for cosine similarity on L2-normalised 16x16 RGB
    fg = torch.from_numpy(feats.astype(np.float32)).to(device)
    fg = fg / fg.norm(dim=1, keepdim=True).clamp_min(1e-6)
    top_sim = np.zeros(n, dtype=np.float32)
    top_idx = np.zeros(n, dtype=np.int64)
    chunk = 2048
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        sim = fg[s:e] @ fg.T                                      # chunk,N
        idx = torch.arange(s, e, device=device)
        sim[torch.arange(e - s, device=device), idx] = -1.0
        vals, inds = sim.max(dim=1)
        top_sim[s:e] = vals.cpu().numpy()
        top_idx[s:e] = inds.cpu().numpy()
    print(f"[near] top1 sim: mean={top_sim.mean():.4f} p50={np.median(top_sim):.4f} "
          f"p90={np.quantile(top_sim,0.9):.4f} p99={np.quantile(top_sim,0.99):.4f}", flush=True)

    # build pair list: mutual unique pairs sorted by sim (top K), plus random control
    pairs = {}
    for i in range(n):
        j = int(top_idx[i])
        if j == i:
            continue
        a, b = (i, j) if i < j else (j, i)
        s = float(top_sim[i])
        if (a, b) not in pairs or s > pairs[(a, b)]:
            pairs[(a, b)] = s
    ranked = sorted(pairs.items(), key=lambda kv: -kv[1])
    k_top = min(args.near_topk, len(ranked))
    top_pairs = ranked[:k_top]
    # mid-similarity pairs and random control
    rng = np.random.default_rng(0)
    rand_pairs = []
    seen = set((a, b) for (a, b), _ in top_pairs)
    max_rand = min(300, max(0, n * (n - 1) // 2 - len(seen)))
    tries = 0
    while len(rand_pairs) < max_rand and tries < 100000:
        tries += 1
        a, b = rng.integers(0, n, size=2)
        if a == b:
            continue
        a, b = (int(min(a, b)), int(max(a, b)))
        if (a, b) in seen:
            continue
        seen.add((a, b)); rand_pairs.append(((a, b), float(min(top_sim[a], top_sim[b]))))

    def eval_pairs(pair_list):
        # cross-style PSNR: apply i's affine to x_i vs its own; and with j's affine
        # reload x_i, gt_i in batches of 32
        gap, adist, sims = [], [], []
        items = [p for p, s in pair_list]
        bs = 32
        with torch.inference_mode():
            for s in range(0, len(items), bs):
                sub = items[s:s + bs]
                xi = torch.stack([ds[a][0] for a, _ in sub]).to(device)
                gi = torch.stack([ds[a][1] for a, _ in sub]).to(device)
                Ti = torch.from_numpy(T[[a for a, _ in sub]]).to(device)
                Tj = torch.from_numpy(T[[b for _, b in sub]]).to(device)
                p_own = psnr_per_image(apply_affine(xi, Ti), gi)
                p_cross = psnr_per_image(apply_affine(xi, Tj), gi)
                gap.extend((p_own - p_cross).cpu().numpy().tolist())
                adist.extend((Tj - Ti).flatten(1).norm(dim=1).cpu().numpy().tolist())
        sims = [s for _, s in pair_list]
        return sims, gap, adist

    near = eval_pairs(top_pairs)
    ctrl = eval_pairs(rand_pairs)
    res["near_duplicate"] = {
        "n_top_pairs": len(top_pairs),
        "top_sim_mean": float(np.mean(near[0])),
        "top_style_gap_mean": float(np.mean(near[1])),
        "top_style_gap_median": float(np.median(near[1])),
        "top_style_gap_gt_1dB_pct": float(np.mean(np.array(near[1]) > 1.0) * 100),
        "top_affine_dist_mean": float(np.mean(near[2])),
        "control_n": len(rand_pairs),
        "control_sim_mean": float(np.mean(ctrl[0])),
        "control_style_gap_mean": float(np.mean(ctrl[1])),
        "control_affine_dist_mean": float(np.mean(ctrl[2])),
        "examples": [
            {"a": names[a], "b": names[b], "sim": float(s),
             "style_gap": float(g), "affine_dist": float(d)}
            for (a, b), s, g, d in list(zip([p for p, _ in top_pairs], near[0], near[1], near[2]))[:10]],
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    np.savez_compressed(str(args.out).replace(".json", "_per_image.npz"),
                        T=T, psnr_in=psnr_in, psnr_aff=psnr_aff,
                        corr=corr, clip=clip, groups=groups, sources=sources,
                        names=np.array(names))
    print(f"[audit] saved {args.out}", flush=True)
    print(json.dumps({k: res[k] for k in ("overall", "per_group", "affine_variance")}, indent=1)[:2000], flush=True)


if __name__ == "__main__":
    main()
