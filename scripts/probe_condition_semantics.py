"""Diagnostic probe: does frozen NORES encode domain / conditioning / target style?

Three questions, all without training the main model:

A. Domain identifiability: linear probe from image statistics, frozen NORES
   stem_in (deg_stem), U (degradation SSM output) and per-cell M,b maps to the
   source group (euvp / uieb / coral), evaluated with class-balanced accuracy.
B. Target-style predictability: linear (ridge) probe from the same features to
   the target (GT) global style: GT mean RGB, std RGB, luma, saturation,
   chroma ratios and the GT-x mean colour correction.  Compared with the
   ceiling obtained from a perfect one-hot domain label ("domain oracle").
C. Gradient share / conflict: mean training objective (L1 + 0.1*grad) gradient
   per source group on a small batch, its norm, share under the actual
   video=5 sampling weights, and pairwise cosine similarity between domains.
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


def img_stats(x: torch.Tensor) -> torch.Tensor:
    """Global statistics of [B,3,H,W] in [0,1] -> [B,14] float32."""
    x = x.float()
    mean = x.mean(dim=(2, 3))                                     # B,3
    std = x.std(dim=(2, 3))
    luma = 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]
    lmean = luma.mean(dim=(1, 2))
    lstd = luma.std(dim=(1, 2))
    mx = x.max(dim=1).values
    mn = x.min(dim=1).values
    sat = (mx - mn) / mx.clamp_min(1e-4)
    dark = mn.mean(dim=(1, 2))
    gx = luma[:, :, 1:] - luma[:, :, :-1]
    gy = luma[:, 1:, :] - luma[:, :-1, :]
    grad = (gx.abs().mean(dim=(1, 2)) + gy.abs().mean(dim=(1, 2))) * 0.5
    rg = mean[:, 0] / mean[:, 1].clamp_min(1e-4)
    bg = mean[:, 2] / mean[:, 1].clamp_min(1e-4)
    return torch.stack([mean[:, 0], mean[:, 1], mean[:, 2],
                        std[:, 0], std[:, 1], std[:, 2],
                        lmean, lstd, sat.mean(dim=(1, 2)), sat.std(dim=(1, 2)),
                        dark, grad, rg, bg], dim=1)


STAT_NAMES = ["mean_R", "mean_G", "mean_B", "std_R", "std_G", "std_B",
              "luma_mean", "luma_std", "sat_mean", "sat_std",
              "dark_mean", "grad_mean", "R/G", "B/G"]

STYLE_NAMES = ["gt_mean_R", "gt_mean_G", "gt_mean_B",
               "gt_std_R", "gt_std_G", "gt_std_B",
               "gt_luma_mean", "gt_luma_std",
               "gt_sat_mean", "gt_sat_std",
               "gt_R/G", "gt_B/G",
               "corr_mean_R", "corr_mean_G", "corr_mean_B", "corr_luma"]


def style_target(x: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    sx, sg = img_stats(x), img_stats(gt)
    corr = sg[:, :3] - sx[:, :3]
    corr_l = sg[:, 6:7] - sx[:, 6:7]
    return torch.cat([sg, corr, corr_l], dim=1)                   # B,16


@torch.inference_mode()
def extract(model, xb: torch.Tensor) -> dict[str, torch.Tensor]:
    from train_enh_gpu import FineSSMLite
    assert isinstance(model, FineSSMLite), type(model)
    b = xb.shape[0]
    j = model.net(xb)
    size = model.stem_size
    xs = F.interpolate(xb, size=(size, size), mode="bilinear", align_corners=False)
    js = F.interpolate(j, size=(size, size), mode="bilinear", align_corners=False)
    fs = model.deg_stem(xs)
    if getattr(model, "use_deg", True):
        u = model.deg_norm(model.deg_ssm(fs + model.deg_pos))
    else:
        u = torch.zeros_like(fs)
    c = model.colour_feature(xb, j)
    p = model.col_head(c).float()                                 # B,12,G,G
    u_mean = u.mean(dim=(2, 3)); u_std = u.std(dim=(2, 3))
    s_mean = fs.mean(dim=(2, 3)); s_std = fs.std(dim=(2, 3))
    m_mean = p[:, :9].mean(dim=(2, 3)); m_std = p[:, :9].std(dim=(2, 3))
    b_mean = p[:, 9:12].mean(dim=(2, 3)); b_std = p[:, 9:12].std(dim=(2, 3))
    return {
        "U": torch.cat([u_mean, u_std], dim=1).float().cpu(),
        "stem_in": torch.cat([s_mean, s_std], dim=1).float().cpu(),
        "M_b": torch.cat([m_mean, m_std, b_mean, b_std], dim=1).float().cpu(),
        "stats": img_stats(xb).float().cpu(),
    }


def ridge_eval(Xtr, Ytr, Xva, Yva, alpha=1.0):
    """Standardised ridge regression; returns per-dim and mean R^2 on val."""
    xm = Xtr.mean(0, keepdims=True); xs = Xtr.std(0, keepdims=True) + 1e-6
    ym = Ytr.mean(0, keepdims=True); ys = Ytr.std(0, keepdims=True) + 1e-6
    A = (Xtr - xm) / xs; B = (Ytr - ym) / ys
    n, d = A.shape
    W = np.linalg.solve(A.T @ A + alpha * np.eye(d), A.T @ B)
    pred = ((Xva - xm) / xs) @ W * ys + ym
    err = ((pred - Yva) ** 2).sum(0)
    sst = ((Yva - Yva.mean(0, keepdims=True)) ** 2).sum(0)
    r2 = 1.0 - err / np.maximum(sst, 1e-12)
    return r2


def fit_logreg(Xtr, ytr, n_cls=3, epochs=400, lr=0.05, wd=1e-4, seed=0):
    torch.manual_seed(seed)
    xm = Xtr.mean(0, keepdims=True); xs = Xtr.std(0, keepdims=True) + 1e-6
    Xt = torch.tensor((Xtr - xm) / xs, dtype=torch.float32)
    yt = torch.tensor(ytr, dtype=torch.long)
    cnt = torch.bincount(yt, minlength=n_cls).float()
    w = torch.where(cnt > 0, cnt.sum() / (n_cls * cnt.clamp_min(1)), torch.ones_like(cnt))
    W = torch.zeros(Xt.shape[1], n_cls, requires_grad=True)
    b = torch.zeros(n_cls, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=lr)
    for _ in range(epochs):
        opt.zero_grad()
        logits = Xt @ W + b
        loss = F.cross_entropy(logits, yt, weight=w) + wd * W.pow(2).sum()
        loss.backward()
        opt.step()
    return (W.detach().numpy(), b.detach().numpy(), xm, xs)


def predict_logreg(model, X):
    W, b, xm, xs = model
    logits = ((X - xm) / xs) @ W + b
    return logits.argmax(1)


def cls_metrics(y, pred, n_cls=3):
    acc = float((y == pred).mean())
    rec = []
    for c in range(n_cls):
        m = y == c
        rec.append(float((pred[m] == c).mean()) if m.any() else float("nan"))
    conf = np.zeros((n_cls, n_cls), dtype=int)
    for a, b in zip(y, pred):
        conf[a, b] += 1
    f1s = []
    for c in range(n_cls):
        tp = ((pred == c) & (y == c)).sum()
        fp = ((pred == c) & (y != c)).sum()
        fn = ((pred != c) & (y == c)).sum()
        f1s.append(float(2 * tp / max(2 * tp + fp + fn, 1)))
    return {"acc": acc, "balanced_acc": float(np.nanmean(rec)),
            "recall": rec, "macro_f1": float(np.mean(f1s)),
            "confusion": conf.tolist()}


def samplable_groups(ds, max_per_group=None, seed=42):
    from xbench import parse_name
    names = ds.base.names
    idx_by = collections.defaultdict(list)
    for i, nm in enumerate(names):
        g, _, _ = parse_name(nm)
        if g in ("coral", "uieb", "euvp"):
            idx_by[g].append(i)
    rng = np.random.default_rng(seed)
    out, labels = [], []
    for gi, g in enumerate(("coral", "uieb", "euvp")):
        ids = idx_by[g]
        if max_per_group is not None and len(ids) > max_per_group:
            ids = sorted(rng.choice(len(ids), max_per_group, replace=False).tolist())
            ids = [idx_by[g][j] for j in ids]
        out.extend(ids); labels.extend([gi] * len(ids))
    return out, np.array(labels), {g: len(idx_by[g]) for g in ("coral", "uieb", "euvp")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--n-train-euvp", type=int, default=1200)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--grad-n", type=int, default=24)
    args = ap.parse_args()

    import xbench
    from xbench import parse_name
    from train_enh_gpu import EvalPairs
    from train_rgb_v7 import gradient_loss

    def parse_group(nm):
        return parse_name(nm)[0]

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    model, meta, _, _, _ = xbench.load_model(args.ckpt, device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    tr = EvalPairs(args.data, "train", size=args.crop)
    va = EvalPairs(args.data, "val", size=args.crop)
    tr_ids, tr_y, tr_counts = samplable_groups(tr, max_per_group=None, seed=42)
    # cap euvp to keep the feature pass fast; keep all uieb/coral
    rng = np.random.default_rng(42)
    idx_g = collections.defaultdict(list)
    for i in tr_ids:
        g = parse_group(tr.base.names[i])
        idx_g[g].append(i)
    euvp_keep = idx_g["euvp"] if len(idx_g["euvp"]) <= args.n_train_euvp else \
        [idx_g["euvp"][j] for j in sorted(rng.choice(len(idx_g["euvp"]), args.n_train_euvp, replace=False))]
    tr_use = sorted(idx_g["coral"] + idx_g["uieb"] + euvp_keep)
    print(f"[cond] train counts(all)={tr_counts} probe_train={len(tr_use)} val={len(va)}", flush=True)

    def collect(ds, idxs):
        feats = collections.defaultdict(list)
        stats, styles = [], []
        loader = DataLoader(torch.utils.data.Subset(ds, idxs), batch_size=args.batch_size,
                            shuffle=False, num_workers=args.workers)
        with torch.inference_mode():
            for bi, (x, gt) in enumerate(loader):
                x = x.to(device); gt = gt.to(device)
                fx = extract(model, x)
                for k, v in fx.items():
                    feats[k].append(v)
                stats.append(img_stats(x).float().cpu())
                styles.append(style_target(x, gt).float().cpu())
                if (bi + 1) % 20 == 0:
                    print(f"  [collect] {bi+1}/{len(loader)}", flush=True)
        return ({k: torch.cat(v).numpy() for k, v in feats.items()},
                torch.cat(stats).numpy(), torch.cat(styles).numpy())

    Xtr, _, Ytr = collect(tr, tr_use)
    tr_y2 = np.array([{"coral": 0, "uieb": 1, "euvp": 2}[parse_group(tr.base.names[i])] for i in tr_use])
    va_ids = list(range(len(va)))
    Xva, _, Yva = collect(va, va_ids)
    va_y = np.array([{"coral": 0, "uieb": 1, "euvp": 2}[parse_group(va.base.names[i])] for i in va_ids])

    res = {"ckpt": str(args.ckpt), "n_probe_train": len(tr_use), "n_val": len(va_ids),
           "train_counts": tr_counts, "feature_dims": {k: int(v.shape[1]) for k, v in Xtr.items()},
           "domain_probe": {}, "style_probe": {}, "condition_means": {}}

    # A. domain classification
    for name, Xt in Xtr.items():
        mdl = fit_logreg(Xt, tr_y2)
        pred = predict_logreg(mdl, Xva[name])
        res["domain_probe"][name] = cls_metrics(va_y, pred)
        print(f"[domain] {name:8s} acc={res['domain_probe'][name]['acc']:.3f} "
              f"bal_acc={res['domain_probe'][name]['balanced_acc']:.3f}", flush=True)

    # condition proxy means per domain (train)
    cond_names = ["luma_mean", "luma_std", "sat_mean", "dark_mean", "grad_mean", "B/G", "R/G"]
    # compute from stats collected for train (Xtr['stats'] is img_stats(x), 14 dims)
    for c, gname in enumerate(("coral", "uieb", "euvp")):
        m = tr_y2 == c
        res["condition_means"][gname] = {
            nm: float(Xtr["stats"][m, STAT_NAMES.index(nm)].mean()) for nm in cond_names}

    # B. target style ridge probes vs one-hot domain oracle
    onehot_tr = np.eye(3)[tr_y2]
    onehot_va = np.eye(3)[va_y]
    r2_dom = ridge_eval(onehot_tr, Ytr, onehot_va, Yva, alpha=1e-3)
    res["style_probe"]["domain_onehot"] = {
        "r2_per_dim": {nm: float(v) for nm, v in zip(STYLE_NAMES, r2_dom)},
        "r2_mean": float(r2_dom.mean()), "r2_correction_mean": float(r2_dom[12:].mean()),
        "r2_gt_style_mean": float(r2_dom[:12].mean())}
    print(f"[style] domain_onehot mean R2={r2_dom.mean():.3f} corr={r2_dom[12:].mean():.3f}", flush=True)
    for name in ("stats", "stem_in", "U", "M_b"):
        r2 = ridge_eval(Xtr[name], Ytr, Xva[name], Yva, alpha=1.0)
        res["style_probe"][name] = {
            "r2_per_dim": {nm: float(v) for nm, v in zip(STYLE_NAMES, r2)},
            "r2_mean": float(r2.mean()), "r2_correction_mean": float(r2[12:].mean()),
            "r2_gt_style_mean": float(r2[:12].mean())}
        print(f"[style] {name:8s} mean R2={r2.mean():.3f} corr={r2[12:].mean():.3f} "
              f"gt_style={r2[:12].mean():.3f}", flush=True)

    # C. gradient share / cosine between domains (L1 + 0.1 gradient loss)
    trainable = [p for p in model.parameters() if True]
    # unfreeze only for gradient computation
    for p in model.parameters():
        p.requires_grad_(True)
    model.train()
    grads = {}
    losses = {}
    for c, gname in enumerate(("coral", "uieb", "euvp")):
        rng_g = np.random.default_rng(100 + c)
        ids = idx_g[gname]
        if len(ids) > args.grad_n:
            ids = [ids[j] for j in sorted(rng_g.choice(len(ids), args.grad_n, replace=False))]
        loader = DataLoader(torch.utils.data.Subset(tr, ids), batch_size=min(args.grad_n, len(ids)),
                            shuffle=False, num_workers=0)
        model.zero_grad(set_to_none=True)
        x, gt = next(iter(loader))
        x = x.to(device); gt = gt.to(device)
        pred = model(x)
        loss = F.l1_loss(pred, gt) + 0.1 * gradient_loss(pred, gt)
        loss.backward()
        g = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1)
                       for p in model.parameters()]).detach().float()
        grads[gname] = g
        losses[gname] = float(loss.detach())
        model.zero_grad(set_to_none=True)
        print(f"[grad] {gname}: loss={losses[gname]:.4f} grad_norm={float(g.norm()):.4f}", flush=True)
    # sampler share under source-weight video=5
    wmap = {"coral": 5.0, "uieb": 1.0, "euvp": 1.0}
    ws = {g: wmap[g] * tr_counts[g] for g in wmap}
    tot = sum(ws.values())
    sampler_share = {g: ws[g] / tot for g in ws}
    gn = {g: float(grads[g].norm()) for g in grads}
    wsum = sum(sampler_share[g] * gn[g] for g in gn)
    res["gradient"] = {
        "n_per_domain": {g: len(idx_g[g]) for g in idx_g},
        "loss": losses, "grad_norm": gn,
        "sampler_share": sampler_share,
        "sampler_grad_share": {g: sampler_share[g] * gn[g] / max(wsum, 1e-12) for g in gn},
        "cosine": {f"{a}-{b}": float(F.cosine_similarity(grads[a][None], grads[b][None]).item())
                   for a in ("coral", "uieb", "euvp") for b in ("coral", "uieb", "euvp") if a < b},
    }
    print("[grad] sampler_share", sampler_share, flush=True)
    print("[grad] grad_share", res["gradient"]["sampler_grad_share"], flush=True)
    print("[grad] cosine", res["gradient"]["cosine"], flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[cond] saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
