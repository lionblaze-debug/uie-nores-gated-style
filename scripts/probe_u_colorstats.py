"""Step 0: linear probe of how well frozen NORES features encode per-cell
colour-degradation statistics.

Target (per 16x16 cell, GT minus input, 12 channels):
    RGB mean diff (3), RGB std diff (3), covariance diff (6: diag R,G,B + offdiag RG,RB,GB)
Feature sets probed with the same linear 1x1 conv head:
    U       : FineSSM degradation feature after deg_stem -> deg_ssm (48 ch)
    stem_in : frozen deg_stem(x_lowres) before the degradation SSM (48 ch)
    stem_out: frozen out_stem(j_lowres) before the colour SSM (48 ch)
    raw     : input cell mean RGB (3) + cell std RGB (3)
Reports per-channel R^2 and raw MAE on the val split for each feature set.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parents[1] / "data" / "video131", HERE.parents[1] / "scripts"):
    if str(_p) not in sys.path and Path(_p).exists():
        sys.path.insert(0, str(_p))


def cell_stats(img: torch.Tensor, grid: int = 16) -> torch.Tensor:
    """img [B,3,H,W] -> [B,12,G,G] mean3 + std3 + cov6 (diag var + 3 offdiag)."""
    mean = F.adaptive_avg_pool2d(img, grid)
    mean_sq = F.adaptive_avg_pool2d(img * img, grid)
    var = (mean_sq - mean * mean).clamp_min(0.0)
    std = var.sqrt()
    covs = []
    for i, j in ((0, 1), (0, 2), (1, 2)):
        p = F.adaptive_avg_pool2d(img[:, i:i + 1] * img[:, j:j + 1], grid)
        covs.append(p - mean[:, i:i + 1] * mean[:, j:j + 1])
    return torch.cat([mean, std, var, *covs], dim=1)     # B, 12, G, G


@torch.inference_mode()
def extract_features(model, xb: torch.Tensor) -> dict[str, torch.Tensor]:
    """Run the frozen NORES internals and return the four probe feature maps."""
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
    fj = model.out_stem(js)
    mean = F.adaptive_avg_pool2d(xb, model.grid)
    m2 = F.adaptive_avg_pool2d(xb * xb, model.grid)
    std = (m2 - mean * mean).clamp_min(0.0).sqrt()
    raw = torch.cat([mean, std], dim=1)
    return {"U": u.float(), "stem_in": fs.float(), "stem_out": fj.float(),
            "raw": raw.float()}


def make_probe(c_in: int) -> nn.Module:
    return nn.Conv2d(c_in, 12, kernel_size=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-train", type=int, default=1024)
    ap.add_argument("--max-val", type=int, default=512)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    import xbench
    from train_enh_gpu import EvalPairs

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    model, meta, _, _, _ = xbench.load_model(args.ckpt, device)
    model.eval()
    grid = int(getattr(model, "grid", 16))

    tr = EvalPairs(args.data, "train", size=args.crop)
    va = EvalPairs(args.data, "val", size=args.crop)
    if args.max_train and len(tr) > args.max_train:
        rng = np.random.default_rng(42)
        tr = torch.utils.data.Subset(tr, sorted(rng.choice(len(tr), args.max_train, replace=False).tolist()))
    if args.max_val and len(va) > args.max_val:
        rng = np.random.default_rng(43)
        va = torch.utils.data.Subset(va, sorted(rng.choice(len(va), args.max_val, replace=False).tolist()))
    print(f"[probe] train imgs={len(tr)} val imgs={len(va)} grid={grid} ckpt={args.ckpt}", flush=True)

    def collect(ds):
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, drop_last=False)
        feats = {k: [] for k in ("U", "stem_in", "stem_out", "raw")}
        tgts = []
        with torch.inference_mode():
            for bi, (x, gt) in enumerate(loader):
                x = x.to(device, non_blocking=True)
                gt = gt.to(device, non_blocking=True)
                t = cell_stats(gt, grid) - cell_stats(x, grid)
                tgts.append(t.float().cpu())
                fx = extract_features(model, x)
                for k in feats:
                    feats[k].append(fx[k].cpu())
                if (bi + 1) % 16 == 0:
                    print(f"  [collect] batch {bi+1}/{len(loader)}", flush=True)
        feats = {k: torch.cat(v, dim=0) for k, v in feats.items()}
        tgt = torch.cat(tgts, dim=0)
        return feats, tgt

    ftr, ttr = collect(tr)
    fva, tva = collect(va)

    # standardise targets with train stats (per channel)
    mu = ttr.mean(dim=(0, 2, 3), keepdim=True)
    sd = ttr.std(dim=(0, 2, 3), keepdim=True).clamp_min(1e-6)
    ttr_z = (ttr - mu) / sd

    results = {"ckpt": str(args.ckpt), "n_train": len(tr), "n_val": len(va),
               "grid": grid,
               "target_names": ["mean_R", "mean_G", "mean_B", "std_R", "std_G", "std_B",
                                "var_R", "var_G", "var_B", "cov_RG", "cov_RB", "cov_GB"],
               "features": {}}

    def r2_metrics(pred_raw: torch.Tensor, tgt_raw: torch.Tensor):
        # pred_raw, tgt_raw: N,12,G,G
        err = (pred_raw - tgt_raw)
        sse = (err ** 2).sum(dim=(0, 2, 3))
        sst = ((tgt_raw - tgt_raw.mean(dim=(0, 2, 3), keepdim=True)) ** 2).sum(dim=(0, 2, 3))
        r2 = (1.0 - sse / sst.clamp_min(1e-12)).tolist()
        mae = err.abs().mean(dim=(0, 2, 3)).tolist()
        base_std = tgt_raw.std(dim=(0, 2, 3)).tolist()
        return r2, mae, base_std

    for name in ("U", "stem_in", "stem_out", "raw"):
        Xtr, Xva = ftr[name], fva[name]
        c_in = Xtr.shape[1]
        probe = make_probe(c_in).to(device)
        nn.init.zeros_(probe.bias)
        opt = torch.optim.AdamW(probe.parameters(), lr=args.lr, weight_decay=1e-4)
        lossf = nn.HuberLoss(delta=1.0)
        n = Xtr.shape[0]
        rng = np.random.default_rng(7)
        for ep in range(args.epochs):
            probe.train()
            perm = torch.from_numpy(rng.permutation(n))
            tot, cnt = 0.0, 0
            for s in range(0, n, args.batch_size):
                idx = perm[s:s + args.batch_size]
                xb = Xtr[idx].to(device)
                yb = ttr_z[idx].to(device)
                pred = probe(xb)
                loss = lossf(pred, yb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                tot += loss.item() * len(idx)
                cnt += len(idx)
            if (ep + 1) % 4 == 0 or ep == 0:
                print(f"  [probe:{name}] ep{ep+1} huber={tot/cnt:.4f}", flush=True)
        probe.eval()
        with torch.no_grad():
            preds = []
            for s in range(0, Xva.shape[0], args.batch_size):
                xb = Xva[s:s + args.batch_size].to(device)
                preds.append(probe(xb).cpu())
            pred_z = torch.cat(preds, dim=0)
        pred_raw = pred_z * sd + mu
        r2, mae, bstd = r2_metrics(pred_raw, tva)
        res = {"c_in": c_in, "r2": r2, "mae": mae, "target_std": bstd,
               "r2_mean": float(np.mean(r2[:3])), "r2_std": float(np.mean(r2[3:6])),
               "r2_cov": float(np.mean(r2[6:])), "r2_all": float(np.mean(r2)),
               "mae_all": float(np.mean(mae))}
        results["features"][name] = res
        print(f"[probe] {name:8s} c_in={c_in:2d} R2 all={res['r2_all']:.3f} "
              f"(mean={res['r2_mean']:.3f} std={res['r2_std']:.3f} cov={res['r2_cov']:.3f}) "
              f"MAE={res['mae_all']:.4f}", flush=True)

    # per-channel table
    for name, res in results["features"].items():
        print(name, "per-channel R2:", [round(v, 3) for v in res["r2"]])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[probe] saved {args.out}")


if __name__ == "__main__":
    main()
