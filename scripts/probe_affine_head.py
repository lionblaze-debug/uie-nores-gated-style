"""D2-v2: fair style-predictability probe with image-space loss.

Instead of regressing raw oracle affine parameters (heavy-tailed, ill
conditioned), train small heads from frozen NORES features to a *bounded
residual affine* y = (I + 0.8*tanh(dM)) y0 + 0.3*tanh(db) at the output,
directly minimising L1 + 0.1*grad against GT on the probe-train subset.
Models:
  const_affine : one learned affine for all images (no conditioning)
  domain_affine: per-source-group affine (perfect domain conditioning)
  linear_feat  : linear head on frozen features
  mlp_feat     : 2-hidden-layer MLP head on frozen features
Comparison on test (crop 256): baseline y0, oracle per-image affine, and
each head.  Also reports train-fit PSNR and holdout L1 to separate
underfitting/overfitting from genuine unpredictability.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import time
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

from probe_affine_ceiling import extract_batch, fit_affine, psnr_per_image  # noqa: E402


def apply_res_affine(y0: torch.Tensor, raw: torch.Tensor) -> torch.Tensor:
    b = y0.shape[0]
    raw = raw.float()
    eye = torch.eye(3, device=y0.device, dtype=torch.float32).view(1, 3, 3)
    M = eye + 0.8 * torch.tanh(raw[:, :9]).view(b, 3, 3)
    bias = 0.3 * torch.tanh(raw[:, 9:12])
    out = torch.einsum("bij,bjhw->bihw", M, y0.float()) + bias[:, :, None, None]
    return out.clamp(0.0, 1.0)


class CondHead(nn.Module):
    """mode: const | domain | linear | mlp"""

    def __init__(self, mode: str, c_in: int, n_dom: int = 3, hid: int = 256):
        super().__init__()
        self.mode = mode
        if mode == "const":
            self.p = nn.Parameter(torch.zeros(12))
        elif mode == "domain":
            self.p = nn.Parameter(torch.zeros(n_dom, 12))
        elif mode == "linear":
            self.lin = nn.Linear(c_in, 12)
            nn.init.zeros_(self.lin.weight); nn.init.zeros_(self.lin.bias)
        elif mode == "mlp":
            self.net = nn.Sequential(
                nn.Linear(c_in, hid), nn.SiLU(inplace=True), nn.Dropout(0.1),
                nn.Linear(hid, hid // 2), nn.SiLU(inplace=True), nn.Dropout(0.1),
                nn.Linear(hid // 2, 12))
            nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
        else:
            raise ValueError(mode)

    def forward(self, x, dom=None):
        if self.mode == "const":
            return self.p.unsqueeze(0).expand(x.shape[0], -1)
        if self.mode == "domain":
            return self.p[dom]
        if self.mode == "linear":
            return self.lin(x)
        return self.net(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--n-train-euvp", type=int, default=1600)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--train-batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    import xbench
    from xbench import parse_name
    from train_enh_gpu import EvalPairs
    from train_rgb_v7 import gradient_loss

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    model, meta, _, _, _ = xbench.load_model(args.ckpt, device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    tr = EvalPairs(args.data, "train", size=args.crop)
    ev = EvalPairs(args.data, "test", size=args.crop)

    names = tr.base.names
    by = collections.defaultdict(list)
    for i, nm in enumerate(names):
        g = parse_name(nm)[0]
        if g in ("coral", "uieb", "euvp"):
            by[g].append(i)
    rng = np.random.default_rng(args.seed)
    euvp_ids = by["euvp"]
    if len(euvp_ids) > args.n_train_euvp:
        sel = sorted(rng.choice(len(euvp_ids), args.n_train_euvp, replace=False))
        euvp_ids = [euvp_ids[j] for j in sel]
    tr_ids = sorted(by["coral"] + by["uieb"] + euvp_ids)
    ev_ids = list(range(len(ev)))
    gmap = {"coral": 0, "uieb": 1, "euvp": 2}
    tr_y = np.array([gmap[parse_name(names[i])[0]] for i in tr_ids])
    ev_y = np.array([gmap[parse_name(ev.base.names[i])[0]] for i in ev_ids])

    def collect(ds, ids, keep_img):
        loader = DataLoader(torch.utils.data.Subset(ds, ids), batch_size=args.batch_size,
                            shuffle=False, num_workers=args.workers)
        X, P0, PA, Y0s, GTs = [], [], [], [], []
        with torch.inference_mode():
            for bi, (x, gt) in enumerate(loader):
                x = x.to(device); gt = gt.to(device)
                f, y0 = extract_batch(model, x)
                X.append(f.numpy())
                P0.append(psnr_per_image(y0, gt).cpu().numpy())
                T, pred = fit_affine(y0, gt)
                PA.append(psnr_per_image(pred, gt).cpu().numpy())
                if keep_img:
                    Y0s.append(y0.to(torch.float16).cpu())
                    GTs.append(gt.to(torch.float16).cpu())
                if (bi + 1) % 25 == 0:
                    print(f"  [collect] {bi+1}/{len(loader)}", flush=True)
        out = {"X": np.concatenate(X), "p0": np.concatenate(P0), "pa": np.concatenate(PA)}
        if keep_img:
            out["y0"] = torch.cat(Y0s); out["gt"] = torch.cat(GTs)
        return out

    print(f"[d2v2] train={len(tr_ids)} test={len(ev_ids)}", flush=True)
    dtr = collect(tr, tr_ids, True)
    dev = collect(ev, ev_ids, True)
    Xtr = dtr["X"].astype(np.float32); Xev = dev["X"].astype(np.float32)
    xm, xs = Xtr.mean(0), Xtr.std(0) + 1e-8
    Ztr_np = ((Xtr - xm) / xs).astype(np.float32)
    Zev_np = ((Xev - xm) / xs).astype(np.float32)
    Ztr = torch.from_numpy(Ztr_np)
    Zev = torch.from_numpy(Zev_np)
    y0_tr, gt_tr = dtr["y0"], dtr["gt"]
    y0_ev, gt_ev = dev["y0"], dev["gt"]
    print(f"[d2v2] baseline test PSNR {dev['p0'].mean():.3f} "
          f"(coral {dev['p0'][ev_y==0].mean():.3f}, uieb {dev['p0'][ev_y==1].mean():.3f}, "
          f"euvp {dev['p0'][ev_y==2].mean():.3f}); oracle affine {dev['pa'].mean():.3f}", flush=True)

    # stratified holdout from probe-train (10%)
    rng2 = np.random.default_rng(0)
    hold = np.zeros(len(tr_ids), dtype=bool)
    for gi in range(3):
        ids = np.where(tr_y == gi)[0]
        rng2.shuffle(ids)
        hold[ids[:max(1, int(0.1 * len(ids)))]] = True
    fit_idx = np.where(~hold)[0]; hold_idx = np.where(hold)[0]

    def psnr_eval(head, X, dom, y0, gt, bs=64):
        head.eval()
        ps = []
        with torch.no_grad():
            for s in range(0, X.shape[0], bs):
                e = min(X.shape[0], s + bs)
                xb = X[s:e].to(device)
                db = dom[s:e].to(device) if dom is not None else None
                raw = head(xb, db)
                out = apply_res_affine(y0[s:e].to(device).float(), raw)
                g = gt[s:e].to(device).float()
                ps.append(psnr_per_image(out, g).cpu().numpy())
        return np.concatenate(ps)

    def train_head(mode, epochs=None):
        epochs = epochs or args.epochs
        head = CondHead(mode, Ztr.shape[1]).to(device)
        opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-3)
        n = len(fit_idx)
        best = (-1e9, None, None)
        t0 = time.time()
        hold_X = Ztr[hold_idx]; hold_y0 = y0_tr[hold_idx]; hold_gt = gt_tr[hold_idx]
        hold_dom = torch.tensor(tr_y[hold_idx], dtype=torch.long)
        for ep in range(epochs):
            head.train()
            perm = torch.randperm(n)
            for s in range(0, n, args.train_batch):
                gi = fit_idx[perm[s:s + args.train_batch].numpy()]
                yb = y0_tr[gi].to(device).float()
                gb = gt_tr[gi].to(device).float()
                xb = torch.from_numpy(Ztr_np[gi]).to(device)
                db = torch.from_numpy(tr_y[gi]).long().to(device) if mode == "domain" else None
                raw = head(xb, db)
                out = apply_res_affine(yb, raw)
                loss = F.l1_loss(out, gb) + 0.1 * gradient_loss(out, gb)
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                opt.step()
            if (ep + 1) % 4 == 0 or ep == epochs - 1:
                hp = psnr_eval(head, hold_X, hold_dom, hold_y0, hold_gt)
                hm = float(hp.mean())
                if hm > best[0]:
                    best = (hm, {k: v.detach().clone() for k, v in head.state_dict().items()}, ep)
        if best[1] is not None:
            head.load_state_dict(best[1])
        sub = fit_idx[:min(len(fit_idx), 512)]
        trp = float(psnr_eval(head, Ztr[sub], torch.tensor(tr_y[sub]),
                              y0_tr[sub], gt_tr[sub]).mean())
        tep = psnr_eval(head, Zev, torch.tensor(ev_y), y0_ev, gt_ev)
        per_g = {g: float(tep[ev_y == i].mean()) for i, g in enumerate(("coral", "uieb", "euvp"))}
        print(f"[d2v2] {mode:12s} holdout_best_ep={best[2]} holdout_psnr={best[0]:.3f} "
              f"trainfit_psnr={trp:.3f} test_psnr={tep.mean():.3f} per_group={per_g} "
              f"({time.time()-t0:.0f}s)", flush=True)
        return {"test_psnr": float(tep.mean()), "per_group": per_g,
                "trainfit_psnr": trp, "holdout_psnr": float(best[0]),
                "holdout_ep": int(best[2]) if best[2] is not None else -1,
                "secs": round(time.time() - t0, 1)}

    res = {"ckpt": str(args.ckpt), "crop": args.crop, "n_probe_train": len(tr_ids),
           "n_test": len(ev_ids),
           "baseline_test": {"psnr": float(dev["p0"].mean()),
                             "per_group": {g: float(dev["p0"][ev_y == i].mean())
                                           for i, g in enumerate(("coral", "uieb", "euvp"))}},
           "oracle_affine_test": {"psnr": float(dev["pa"].mean()),
                                  "per_group": {g: float(dev["pa"][ev_y == i].mean())
                                                for i, g in enumerate(("coral", "uieb", "euvp"))}},
           "methods": {}}
    for mode in ("const", "domain", "linear", "mlp"):
        res["methods"][mode] = train_head(mode)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[d2v2] saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
