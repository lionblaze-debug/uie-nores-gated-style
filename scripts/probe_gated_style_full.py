"""D3-full: gated style head trained / evaluated on the FULL-image protocol.

D3 (crop-256) showed the residual-affine MLP captures +1.2 dB on UIEB and
+1.2 dB on coral on centre crops, and the per-image gate turns that into
+0.10 pooled PSNR.  But on the official full-image test protocol the same
heads lost ~0.2 pooled (coral collapsed) because the style head was trained
on a fixed 256 centre crop (features and loss from a single region), while at
full-image inference both the backbone output and the feature statistics come
from the whole image.

This script removes that train/test mismatch: features are computed from the
full image, the residual affine is fit against the full image (random 256
crops for the loss, early stopping on full-image holdout PSNR), and final
evaluation is the exact xbench full-image test protocol (1352 pairs).

Protocol
  * train set (probe-full) = all train coral + UIEB + capped EUVP, full images.
  * FX: full-input feature vector (same taps as D2/D3), y0: frozen model output.
  * loss per step: L1 + 0.1*grad on a random 256 crop of (y0, gt).
  * gate: scalar per image, y = clamp(y0 + g*(Affine(y0)-y0)); phase-1 warmup
    keeps the gate open while the style MLP learns; phase-2 trains the gate
    with a small L1 penalty.
  * model selection: stratified 10% holdout of the probe-full train set,
    full-image PSNR; test split never used for early stopping.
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
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parents[1] / "data" / "video131", HERE.parents[1] / "scripts"):
    if str(_p) not in sys.path and Path(_p).exists():
        sys.path.insert(0, str(_p))

from probe_affine_ceiling import psnr_per_image  # noqa: E402
from probe_gated_style import (  # noqa: E402
    GatedStyleHead, apply_style, features_and_y0, stratified_boot,
)


def load_pair(root: Path, split: str, fname: str):
    a = Image.open(root / split / "input" / fname).convert("RGB")
    b = Image.open(root / split / "target" / fname).convert("RGB")
    if a.size != b.size:
        b = b.resize(a.size, Image.BICUBIC)
    aa = np.asarray(a, dtype=np.float32) / 255.0
    bb = np.asarray(b, dtype=np.float32) / 255.0
    return aa, bb


def pad_arr(arr: np.ndarray, m: int = 8) -> np.ndarray:
    h, w = arr.shape[:2]
    ph, pw = (-h) % m, (-w) % m
    if ph or pw:
        arr = np.pad(arr, ((0, ph), (0, pw), (0, 0)), mode="edge")
    return arr


@torch.inference_mode()
def feats_and_y0(model, xb: torch.Tensor):
    return features_and_y0(model, xb)


def collect(model, root: Path, split: str, names, groups, device, tag=""):
    X, Y0, GT, P = [], [], [], []
    t0 = time.time()
    for i, fname in enumerate(names, 1):
        a, b = load_pair(root, split, fname)
        h, w = a.shape[:2]
        x = torch.from_numpy(pad_arr(a).transpose(2, 0, 1).copy()).unsqueeze(0).to(device)
        with torch.inference_mode():
            f, y0 = feats_and_y0(model, x)
        y0 = y0[:, :, :h, :w].half().cpu()[0]
        gt = torch.from_numpy(b.transpose(2, 0, 1).copy()).half()
        X.append(f.cpu().numpy()[0].astype(np.float32))
        Y0.append(y0); GT.append(gt)
        P.append(float(psnr_per_image(y0.float().unsqueeze(0), gt.float().unsqueeze(0))[0]))
        if i % 100 == 0 or i == len(names):
            print(f"  [collect {split} {tag}] {i}/{len(names)} ({time.time()-t0:.0f}s)", flush=True)
    return {"X": np.stack(X), "y0": Y0, "gt": GT, "p0": np.array(P, dtype=np.float64)}


def batch_crops(Y0, GT, idxs, C: int, rng, device):
    ys, gs = [], []
    for i in idxs:
        y = Y0[i]; g = GT[i]
        h, w = y.shape[-2:]
        if h < C or w < C:
            ph, pw = max(0, C - h), max(0, C - w)
            y = F.pad(y.float().unsqueeze(0), (0, pw, 0, ph), mode="replicate").squeeze(0)
            g = F.pad(g.float().unsqueeze(0), (0, pw, 0, ph), mode="replicate").squeeze(0)
            h, w = y.shape[-2:]
        top = int(rng.integers(0, h - C + 1)); left = int(rng.integers(0, w - C + 1))
        ys.append(y[:, top:top + C, left:left + C])
        gs.append(g[:, top:top + C, left:left + C])
    return torch.stack(ys).to(device).float(), torch.stack(gs).to(device).float()


def psnr_on_full(head, Xz, Y0, GT, idxs, device):
    """Full-image PSNR for the given indices (no crop)."""
    head.eval()
    ps, gs = [], []
    with torch.no_grad():
        for i in idxs:
            raw, g = head(Xz[i:i + 1].to(device))
            out = apply_style(Y0[i].float().unsqueeze(0).to(device), raw, g)
            gt = GT[i].float().unsqueeze(0).to(device)
            ps.append(float(psnr_per_image(out, gt)[0]))
            gs.append(float(g.item()))
    return np.array(ps), np.array(gs)


def summarize(base, new, groups, n_boot=20000):
    out = {"pooled": float(new.mean()),
           "vs_base_pooled": stratified_boot(base, new, groups, n_boot),
           "groups": {}, "delta": float(new.mean() - base.mean())}
    for g in ("coral", "uieb", "euvp"):
        idx = np.where(groups == g)[0]
        if len(idx) == 0:
            continue
        rng = np.random.default_rng(1)
        d = new[idx] - base[idx]
        k = len(d)
        samp = d[rng.integers(0, k, size=(n_boot, k))].mean(1)
        lo, hi = np.percentile(samp, [2.5, 97.5])
        p = float(2 * min((samp <= 0).mean(), (samp >= 0).mean()))
        out["groups"][g] = {"n": int(k), "base": float(base[idx].mean()),
                            "new": float(new[idx].mean()), "delta": float(d.mean()),
                            "ci95": [float(lo), float(hi)], "p": p}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--npz", type=Path, default=None)
    ap.add_argument("--tag", default="norES")
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--n-train-euvp", type=int, default=1600)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--warmup", type=int, default=15)
    ap.add_argument("--train-batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--gate-reg", type=float, default=0.001)
    ap.add_argument("--holdout-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--methods", default="mlp,gate")
    ap.add_argument("--limit-train", type=int, default=0, help="smoke: cap probe-full train")
    ap.add_argument("--test-per-group", type=int, default=0, help="smoke: cap test per group")
    ap.add_argument("--save-heads", type=Path, default=None)
    args = ap.parse_args()

    import xbench
    from xbench import parse_name
    from train_rgb_v7 import gradient_loss

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    model, _, _, _, _ = xbench.load_model(args.ckpt, device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    root = args.data
    tr_names_all = sorted(p.name for p in (root / "train" / "input").iterdir() if p.is_file())
    by = collections.defaultdict(list)
    for nm in tr_names_all:
        g = parse_name(nm)[0]
        if g in ("coral", "uieb", "euvp"):
            by[g].append(nm)
    rng = np.random.default_rng(args.seed)
    euvp = list(by["euvp"])
    if len(euvp) > args.n_train_euvp:
        sel = sorted(rng.choice(len(euvp), args.n_train_euvp, replace=False))
        euvp = [euvp[j] for j in sel]
    tr_names = by["coral"] + by["uieb"] + euvp
    if args.limit_train:
        tr_names = tr_names[:args.limit_train]
    tr_groups = np.array([parse_name(n)[0] for n in tr_names])

    te_names = []
    for f in sorted(p.name for p in (root / "test" / "input").iterdir() if p.is_file()):
        g = parse_name(f)[0]
        if g in ("coral", "uieb", "euvp"):
            te_names.append(f)
    if args.test_per_group:
        cnt = collections.Counter(); sel = []
        for f in te_names:
            g = parse_name(f)[0]
            if cnt[g] < args.test_per_group:
                sel.append(f); cnt[g] += 1
        te_names = sel
    te_groups = np.array([parse_name(n)[0] for n in te_names])

    print(f"[d3full] {args.tag} train={len(tr_names)} test={len(te_names)} device={device}", flush=True)
    dtr = collect(model, root, "train", tr_names, tr_groups, device, "train")
    dte = collect(model, root, "test", te_names, te_groups, device, "test")
    Xtr, Xte = dtr["X"], dte["X"]
    xm, xs = Xtr.mean(0), Xtr.std(0) + 1e-8
    Ztr = torch.from_numpy(((Xtr - xm) / xs).astype(np.float32))
    Zte = torch.from_numpy(((Xte - xm) / xs).astype(np.float32))
    y0_tr, gt_tr = dtr["y0"], dtr["gt"]
    y0_te, gt_te = dte["y0"], dte["gt"]
    p0_tr, p0_te = dtr["p0"], dte["p0"]

    print(f"[d3full] baseline FULL test PSNR {p0_te.mean():.3f} "
          f"(coral {p0_te[te_groups=='coral'].mean():.3f}, "
          f"uieb {p0_te[te_groups=='uieb'].mean():.3f}, "
          f"euvp {p0_te[te_groups=='euvp'].mean():.3f})", flush=True)

    rng2 = np.random.default_rng(0)
    hold = np.zeros(len(tr_names), dtype=bool)
    for gname in ("coral", "uieb", "euvp"):
        ids = np.where(tr_groups == gname)[0]
        if len(ids) == 0:
            continue
        rng2.shuffle(ids)
        hold[ids[:max(1, int(args.holdout_frac * len(ids)))]] = True
    fit_idx = np.where(~hold)[0]; hold_idx = np.where(hold)[0]
    print(f"[d3full] fit={len(fit_idx)} holdout={len(hold_idx)}", flush=True)

    def train_head(mode: str):
        use_gate = (mode == "gate")
        head = GatedStyleHead(Ztr.shape[1], use_gate=use_gate).to(device)
        opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-3)
        rngt = np.random.default_rng(args.seed + (100 if use_gate else 0))
        best = (-1e9, None, -1, None)
        t0 = time.time()
        for ep in range(args.epochs):
            if use_gate:
                head.force_open = ep < args.warmup
            head.train()
            perm = rngt.permutation(fit_idx)
            for s in range(0, len(perm), args.train_batch):
                gi = perm[s:s + args.train_batch]
                yb, gb = batch_crops(y0_tr, gt_tr, gi, args.crop, rngt, device)
                xb = Ztr[gi].to(device)
                raw, g = head(xb)
                out = apply_style(yb, raw, g)
                loss = F.l1_loss(out, gb) + 0.1 * gradient_loss(out, gb)
                if use_gate and not head.force_open:
                    loss = loss + args.gate_reg * g.mean()
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                opt.step()
            if ep % 2 == 1 or ep == args.epochs - 1:
                hps, hgs = psnr_on_full(head, Ztr, y0_tr, gt_tr, hold_idx, device)
                hm = float(hps.mean())
                if hm > best[0]:
                    best = (hm, {k: v.detach().clone() for k, v in head.state_dict().items()},
                            ep, float(hgs.mean()))
                if ep % 10 == 9 or (use_gate and ep >= args.warmup and ep < args.warmup + 3):
                    print(f"  [{args.tag} {mode}] ep{ep+1} holdout_full {hm:.3f} "
                          f"(best {best[0]:.3f}@{best[2]+1}) gate_mean={hgs.mean():.3f} "
                          f"({time.time()-t0:.0f}s)", flush=True)
        if best[1] is not None:
            head.load_state_dict(best[1])
        tps, tgs = psnr_on_full(head, Zte, y0_te, gt_te, np.arange(len(te_names)), device)
        res = summarize(p0_te, tps, te_groups)
        res.update({
            "holdout_best_psnr": float(best[0]),
            "holdout_best_ep": int(best[2]),
            "gate": {
                g: {"mean": float(tgs[te_groups == g].mean()),
                    "median": float(np.median(tgs[te_groups == g])),
                    "frac_open_(>0.5)": float((tgs[te_groups == g] > 0.5).mean()),
                    "frac_closed_(<0.1)": float((tgs[te_groups == g] < 0.1).mean())}
                for g in ("coral", "uieb", "euvp")},
            "secs": round(time.time() - t0, 1),
        })
        print(f"[d3full] {args.tag} {mode:4s} FULL test {res['pooled']:.3f} "
              f"vs_base {res['vs_base_pooled']['delta']:+.4f} "
              f"CI[{res['vs_base_pooled']['ci95'][0]:+.4f},{res['vs_base_pooled']['ci95'][1]:+.4f}] "
              f"p={res['vs_base_pooled']['p']:.3f} "
              f"{ {g: round(v['delta'],3) for g,v in res['groups'].items()} } "
              f"gate={ {g: round(v['mean'],2) for g,v in res['gate'].items()} }", flush=True)
        return head, res, tps, tgs

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    result = {
        "tag": args.tag, "ckpt": str(args.ckpt), "protocol": "full",
        "probe_train": len(tr_names), "test": len(te_names),
        "config": {"epochs": args.epochs, "warmup": args.warmup, "lr": args.lr,
                   "gate_reg": args.gate_reg, "seed": args.seed, "hid": 256,
                   "n_train_euvp": args.n_train_euvp, "crop_loss": args.crop},
        "baseline": {
            "psnr": float(p0_te.mean()),
            "groups": {g: float(p0_te[te_groups == g].mean())
                       for g in ("coral", "uieb", "euvp")}},
        "methods": {},
    }
    heads, arrays = {}, {"base": p0_te}
    for mode in methods:
        head, res, tps, tgs = train_head(mode)
        heads[mode] = head
        result["methods"][mode] = res
        arrays[f"{mode}_psnr"] = tps
        arrays[f"{mode}_gate"] = tgs
        if "gate" in result["methods"] and "mlp" in result["methods"]:
            result["gate_vs_mlp"] = stratified_boot(
                arrays["mlp_psnr"], arrays["gate_psnr"], te_groups)
            oracle = np.maximum(arrays["base"], arrays["gate_psnr"])
            result["oracle_gate_upper"] = summarize(arrays["base"], oracle, te_groups)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")

    if args.save_heads is not None:
        args.save_heads.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "methods": {m: {k: v.detach().cpu() for k, v in h.state_dict().items()}
                        for m, h in heads.items()},
            "xm": xm, "xs": xs, "d_in": int(Ztr.shape[1]), "hid": 256,
        }, args.save_heads)
        print(f"[d3full] saved heads {args.save_heads}", flush=True)

    if args.npz:
        save = {"groups": te_groups, "names": np.array(te_names)}
        for k, v in arrays.items():
            save[k] = np.asarray(v)
        args.npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.npz, **save)
        print(f"[d3full] saved {args.npz}", flush=True)
    print(f"[d3full] saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
