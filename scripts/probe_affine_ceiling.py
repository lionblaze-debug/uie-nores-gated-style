"""D2: how much of the per-image colour style is predictable nonlinearly?

Target: oracle per-image affine T such that gt ~ [y0, 1] @ T where y0 is the
frozen NORES output (clamped).  Predict T from frozen input features:
  * features: backbone enc1/enc2/enc3 global (mean,std) pools + FineSSM U pool
    + deg_stem pool + M,b pool + raw image stats (~680 dims)
  * predictors: linear ridge, MLP (nonlinear), kNN over probe-train styles,
    and domain-mean affine (perfect domain conditioning upper reference)
Evaluate on the test split (1352) at 256 centre crop: PSNR of
  T_hat(y0) vs GT, and R^2 of predicted 12 affine params.
This tells whether the residual style is merely not linearly/weakly modelled
or genuinely unpredictable (near-duplicate-like inputs having different T).
"""
from __future__ import annotations

import argparse
import collections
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


def psnr_per_image(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    mse = (a.float() - b.float()).pow(2).mean(dim=(1, 2, 3)).clamp_min(1e-10)
    return -10.0 * torch.log10(mse)


def fit_affine(x: torch.Tensor, gt: torch.Tensor):
    b, _, h, w = x.shape
    xf = x.float().flatten(2).transpose(1, 2)
    ones = torch.ones(b, xf.shape[1], 1, device=x.device, dtype=x.dtype)
    A = torch.cat([xf, ones], dim=2)
    Y = gt.float().flatten(2).transpose(1, 2)
    XtX = A.transpose(1, 2) @ A + 1e-4 * torch.eye(4, device=x.device, dtype=x.dtype)
    XtY = A.transpose(1, 2) @ Y
    T = torch.linalg.solve(XtX, XtY)
    pred = (A @ T).transpose(1, 2).view(b, 3, h, w).clamp(0.0, 1.0)
    return T, pred


def apply_affine(x: torch.Tensor, T: torch.Tensor) -> torch.Tensor:
    b, _, h, w = x.shape
    xf = x.float().flatten(2).transpose(1, 2)
    ones = torch.ones(b, xf.shape[1], 1, device=x.device, dtype=x.dtype)
    return (torch.cat([xf, ones], dim=2) @ T).transpose(1, 2).view(b, 3, h, w).clamp(0.0, 1.0)


def img_stats(x: torch.Tensor) -> torch.Tensor:
    x = x.float()
    mean = x.mean(dim=(2, 3)); std = x.std(dim=(2, 3))
    luma = 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]
    lmean = luma.mean(dim=(1, 2)); lstd = luma.std(dim=(1, 2))
    mx = x.max(dim=1).values; mn = x.min(dim=1).values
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


@torch.inference_mode()
def extract_batch(model, xb):
    """One forward through backbone + FineSSM; returns features and y0."""
    acts = {}
    hooks = []
    for nm, mod in (("e1", model.net.enc1), ("e2", model.net.enc2), ("e3", model.net.enc3)):
        hooks.append(mod.register_forward_hook(lambda m, i, o, nm=nm: acts.__setitem__(nm, o)))
    y0 = model(xb)
    for h in hooks:
        h.remove()
    feats = []
    for nm in ("e1", "e2", "e3"):
        a = acts[nm].float()
        feats += [a.mean(dim=(2, 3)), a.std(dim=(2, 3))]
    # FineSSM internals
    j = y0 if False else None
    size = model.stem_size
    xs = F.interpolate(xb, size=(size, size), mode="bilinear", align_corners=False)
    js = F.interpolate(y0, size=(size, size), mode="bilinear", align_corners=False)
    fs = model.deg_stem(xs)
    if getattr(model, "use_deg", True):
        u = model.deg_norm(model.deg_ssm(fs + model.deg_pos))
    else:
        u = torch.zeros_like(fs)
    c = model.colour_feature(xb, y0)
    p = model.col_head(c).float()
    feats += [u.mean(dim=(2, 3)), u.std(dim=(2, 3)),
              fs.mean(dim=(2, 3)), fs.std(dim=(2, 3)),
              p[:, :9].mean(dim=(2, 3)), p[:, :9].std(dim=(2, 3)),
              p[:, 9:12].mean(dim=(2, 3)), p[:, 9:12].std(dim=(2, 3)),
              img_stats(xb)]
    return torch.cat(feats, dim=1).float().cpu(), y0.float()


def r2_metric(pred, true):
    ss_res = ((pred - true) ** 2).sum(0)
    ss_tot = ((true - true.mean(0, keepdims=True)) ** 2).sum(0)
    return 1.0 - ss_res / np.maximum(ss_tot, 1e-12)


def group_of(name: str) -> str:
    from xbench import parse_name
    return parse_name(name)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--n-train-euvp", type=int, default=1600)
    ap.add_argument("--n-train-cap", type=int, default=0)
    ap.add_argument("--eval-split", default="test")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    import xbench
    from xbench import parse_name
    from train_enh_gpu import EvalPairs

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    model, meta, _, _, _ = xbench.load_model(args.ckpt, device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    tr = EvalPairs(args.data, "train", size=args.crop)
    ev = EvalPairs(args.data, args.eval_split, size=args.crop)

    def subset_ids(ds, n_euvp):
        names = ds.base.names
        by = collections.defaultdict(list)
        for i, nm in enumerate(names):
            g = parse_name(nm)[0]
            if g in ("coral", "uieb", "euvp"):
                by[g].append(i)
        rng = np.random.default_rng(args.seed)
        keep = list(by["coral"]) + list(by["uieb"])
        ev_ids = by["euvp"]
        if len(ev_ids) > n_euvp:
            sel = sorted(rng.choice(len(ev_ids), n_euvp, replace=False))
            ev_ids = [ev_ids[j] for j in sel]
        keep += ev_ids
        ids = sorted(keep)
        labels = np.array([{"coral": 0, "uieb": 1, "euvp": 2}[parse_name(names[i])[0]] for i in ids])
        return ids, labels

    tr_ids, tr_y = subset_ids(tr, args.n_train_euvp)
    ev_ids = list(range(len(ev)))
    ev_y = np.array([{"coral": 0, "uieb": 1, "euvp": 2}[parse_name(ev.base.names[i])[0]] for i in ev_ids])
    print(f"[d2] probe-train={len(tr_ids)} ({collections.Counter(tr_y.tolist())}) "
          f"eval({args.eval_split})={len(ev_ids)} counts={collections.Counter(ev_y.tolist())}", flush=True)

    def collect(ds, ids):
        loader = DataLoader(torch.utils.data.Subset(ds, ids), batch_size=args.batch_size,
                            shuffle=False, num_workers=args.workers)
        feats, Ts, y0s, gts = [], [], [], []
        p0, paff = [], []
        with torch.inference_mode():
            for bi, (x, gt) in enumerate(loader):
                x = x.to(device); gt = gt.to(device)
                f, y0 = extract_batch(model, x)
                feats.append(f)
                psnr0 = psnr_per_image(y0, gt)
                T, pred = fit_affine(y0, gt)
                p0.append(psnr0.cpu()); paff.append(psnr_per_image(pred, gt).cpu())
                Ts.append(T.float().cpu())
                if keep_images:
                    y0s.append(y0.to(torch.float16).cpu()); gts.append(gt.to(torch.float16).cpu())
                if (bi + 1) % 20 == 0:
                    print(f"  [collect] {bi+1}/{len(loader)}", flush=True)
        out = {"X": torch.cat(feats).numpy(), "T": torch.cat(Ts).numpy(),
               "psnr0": torch.cat(p0).numpy(), "psnr_aff": torch.cat(paff).numpy()}
        if keep_images:
            out["y0"] = y0s; out["gt"] = gts
        return out

    keep_images = False
    dtr = collect(tr, tr_ids)
    keep_images = True
    dev = collect(ev, ev_ids)
    Xtr, Ttr = dtr["X"].astype(np.float64), dtr["T"].reshape(len(tr_ids), 12).astype(np.float64)
    Xev, Tev = dev["X"].astype(np.float64), dev["T"].reshape(len(ev_ids), 12).astype(np.float64)
    y0_list, gt_list = dev["y0"], dev["gt"]

    # standardise features
    xm, xs = Xtr.mean(0), Xtr.std(0) + 1e-8
    Ztr = (Xtr - xm) / xs
    Zev = (Xev - xm) / xs
    tm, ts = Ttr.mean(0), Ttr.std(0) + 1e-8
    Ttr_z = (Ttr - tm) / ts

    def eval_T(Tpred_z, labels, tag, need_images=False):
        Tpred = Tpred_z * ts + tm
        Tpt = torch.from_numpy(Tpred.astype(np.float32))
        ps = []
        if need_images:
            k = 0
            for y0b, gtb in zip(y0_list, gt_list):
                n = y0b.shape[0]
                Tb = Tpt[k:k + n].to(device)
                yb = y0b.float().to(device); gb = gtb.float().to(device)
                ps.append(psnr_per_image(apply_affine(yb, Tb), gb).cpu().numpy())
                k += n
            ps = np.concatenate(ps)
        else:
            ps = None
        return Tpred, ps

    result = {"ckpt": str(args.ckpt), "eval_split": args.eval_split,
              "n_probe_train": len(tr_ids), "n_eval": len(ev_ids), "crop": args.crop,
              "baseline_psnr": float(dev["psnr0"].mean()),
              "oracle_affine_psnr": float(dev["psnr_aff"].mean()),
              "per_group": {"baseline": {}, "oracle_affine": {}}, "methods": {}}
    gnames = ["coral", "uieb", "euvp"]
    for gi, g in enumerate(gnames):
        m = ev_y == gi
        result["per_group"]["baseline"][g] = float(dev["psnr0"][m].mean())
        result["per_group"]["oracle_affine"][g] = float(dev["psnr_aff"][m].mean())

    # (a) domain-mean affine (perfect domain conditioning reference)
    Tdom = np.zeros_like(Ttr)
    for gi in range(3):
        Tdom[tr_y == gi] = Ttr[tr_y == gi].mean(0)
    dom_mean_z = (Tdom.mean(0) - tm) / ts  # careful: use per-image domain mean
    Tpred_dom = np.zeros_like(Tev)
    for gi in range(3):
        Tpred_dom[ev_y == gi] = Ttr[tr_y == gi].mean(0)
    # apply
    def apply_Tpred(Tpred):
        Tpt = torch.from_numpy(Tpred.astype(np.float32)).reshape(-1, 4, 3)
        ps = []; k = 0
        for y0b, gtb in zip(y0_list, gt_list):
            n = y0b.shape[0]
            Tb = Tpt[k:k + n].to(device)
            yb = y0b.float().to(device); gb = gtb.float().to(device)
            ps.append(psnr_per_image(apply_affine(yb, Tb), gb).cpu().numpy())
            k += n
        return np.concatenate(ps)
    def add_method(name, Tpred):
        ps = apply_Tpred(Tpred)
        r2 = r2_metric(Tpred, Tev)
        result["methods"][name] = {
            "psnr": float(ps.mean()), "r2_mean": float(r2.mean()),
            "per_group": {g: float(ps[ev_y == i].mean()) for i, g in enumerate(gnames)},
            "r2_per_param": [float(v) for v in r2]}
        gstr = str({g: round(float(ps[ev_y == i].mean()), 3) for i, g in enumerate(gnames)})
        print(f"[d2] {name:12s} PSNR={ps.mean():.3f} (base {dev['psnr0'].mean():.3f}, "
              f"oracle {dev['psnr_aff'].mean():.3f}) R2={r2.mean():.3f} groups={gstr}", flush=True)
        return ps

    # domain-mean
    add_method("domain_mean", Tpred_dom)

    # (b) ridge
    alpha = 10.0
    W = np.linalg.solve(Ztr.T @ Ztr + alpha * np.eye(Ztr.shape[1]), Ztr.T @ Ttr_z)
    T_ridge_z = Zev @ W
    add_method("ridge", T_ridge_z * ts + tm)

    # (c) kNN (k=5 cosine on standardised features)
    knn_pred = np.zeros_like(Tev)
    Ztr_n = Ztr / (np.linalg.norm(Ztr, axis=1, keepdims=True) + 1e-8)
    Zev_n = Zev / (np.linalg.norm(Zev, axis=1, keepdims=True) + 1e-8)
    for s in range(0, len(Zev_n), 256):
        e = min(len(Zev_n), s + 256)
        sim = Zev_n[s:e] @ Ztr_n.T
        idx = np.argpartition(-sim, 5, axis=1)[:, :5]
        w = np.take_along_axis(sim, idx, axis=1)
        w = np.maximum(w, 0) + 1e-6
        w = w / w.sum(1, keepdims=True)
        knn_pred[s:e] = (Ttr[idx] * w[:, :, None]).sum(1)
    add_method("knn5", knn_pred)

    # (d) MLP with internal early-stop split (90/10 stratified)
    rng = np.random.default_rng(0)
    val_mask = np.zeros(len(tr_ids), dtype=bool)
    for gi in range(3):
        ids_g = np.where(tr_y == gi)[0]
        rng.shuffle(ids_g)
        val_mask[ids_g[:max(1, int(0.1 * len(ids_g)))]] = True
    tr_mask = ~val_mask
    torch.manual_seed(0)
    mlp = nn.Sequential(nn.Linear(Ztr.shape[1], 512), nn.SiLU(inplace=True), nn.Dropout(0.1),
                        nn.Linear(512, 256), nn.SiLU(inplace=True), nn.Dropout(0.1),
                        nn.Linear(256, 12)).to(device)
    opt = torch.optim.AdamW(mlp.parameters(), lr=1e-3, weight_decay=1e-3)
    Xt = torch.tensor(Ztr[tr_mask], dtype=torch.float32, device=device)
    Yt = torch.tensor(Ttr_z[tr_mask], dtype=torch.float32, device=device)
    Xh = torch.tensor(Ztr[val_mask], dtype=torch.float32, device=device)
    Yh = torch.tensor(Ttr_z[val_mask], dtype=torch.float32, device=device)
    best = (1e9, None)
    epochs = 200
    bs = 256
    for ep in range(epochs):
        mlp.train()
        perm = torch.randperm(Xt.shape[0], device=device)
        for s in range(0, Xt.shape[0], bs):
            idx = perm[s:s + bs]
            opt.zero_grad()
            loss = F.mse_loss(mlp(Xt[idx]), Yt[idx])
            loss.backward(); opt.step()
        if (ep + 1) % 10 == 0 or ep == epochs - 1:
            mlp.eval()
            with torch.no_grad():
                hv = F.mse_loss(mlp(Xh), Yh).item()
            if hv < best[0]:
                best = (hv, {k: v.detach().clone() for k, v in mlp.state_dict().items()})
    mlp.load_state_dict(best[1])
    mlp.eval()
    with torch.no_grad():
        T_mlp_z = mlp(torch.tensor(Zev, dtype=torch.float32, device=device)).cpu().numpy()
    add_method("mlp", T_mlp_z * ts + tm)
    result["mlp_holdout_mse"] = float(best[0])

    result["concat_dim"] = int(Ztr.shape[1])
    result["baseline_psnr_per_group"] = {g: result["per_group"]["baseline"][g] for g in gnames}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[d2] saved {args.out}")


if __name__ == "__main__":
    main()
