"""D3: confidence-gated per-image style head on frozen NORES / DCNRES features.

Motivation (D2-v2): a residual-affine MLP on frozen pooled features already
captures +0.96 dB on UIEB and +1.06 dB on coral, but costs -0.24 dB on EUVP, so
the pooled test score drops slightly.  The styles of coral/UIEB are captured by
the head while EUVP's diverse styles are hurt; a per-image gate should open
only where the correction helps.

y = clamp(y0 + g(f) * (Affine_theta(f)(y0) - y0))

Training (same protocol as D2-v2 for comparability):
  * probe-train = all train coral + UIEB + capped EUVP, 256 centre crop.
  * phase 1 (warmup epochs): gate forced open (=1), only the style MLP trains.
  * phase 2: gate network trains jointly (initialised near open, bias 4.0),
    with a small L1 penalty on g to prefer staying closed when uncertain.
  * model selection on a stratified 10% holdout of probe-train (PSNR with the
    gating active); the test split is never used for early stopping.

Outputs
  * test centre-crop-256 per-image PSNR (baseline y0, mlp, gate), gate stats
    and stratified paired bootstrap CIs vs baseline and vs the ungated MLP.
  * optional full-image test protocol (- full) evaluated on the same selected
    heads, so gains are confirmed outside the 256 crop protocol.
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
from PIL import Image
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parents[1] / "data" / "video131", HERE.parents[1] / "scripts"):
    if str(_p) not in sys.path and Path(_p).exists():
        sys.path.insert(0, str(_p))

from probe_affine_ceiling import extract_batch, img_stats, psnr_per_image  # noqa: E402


# ----------------------------------------------------------------------------
# model / feature helpers
# ----------------------------------------------------------------------------
@torch.inference_mode()
def features_and_y0(model, xb: torch.Tensor):
    """Same feature vector as probe_affine_ceiling.extract_batch but on-device."""
    acts = {}
    hooks = []
    for nm, mod in (("e1", model.net.enc1), ("e2", model.net.enc2),
                    ("e3", model.net.enc3)):
        hooks.append(mod.register_forward_hook(
            lambda m, i, o, nm=nm: acts.__setitem__(nm, o)))
    y0 = model(xb)
    for h in hooks:
        h.remove()
    feats = []
    for nm in ("e1", "e2", "e3"):
        a = acts[nm].float()
        feats += [a.mean(dim=(2, 3)), a.std(dim=(2, 3))]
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
    pm, pb = p[:, :min(9, p.shape[1])], p[:, 9:12]
    feats += [u.mean(dim=(2, 3)), u.std(dim=(2, 3)),
              fs.mean(dim=(2, 3)), fs.std(dim=(2, 3)),
              pm.mean(dim=(2, 3)), pm.std(dim=(2, 3))]
    if pb.shape[1] > 0:
        feats += [pb.mean(dim=(2, 3)), pb.std(dim=(2, 3))]
    feats += [img_stats(xb)]
    return torch.cat(feats, dim=1).float(), y0.float()


def apply_style(y0: torch.Tensor, raw: torch.Tensor, g: torch.Tensor | None) -> torch.Tensor:
    """Bounded residual affine; g [B] in [0,1] blends between y0 and affine(y0)."""
    b = y0.shape[0]
    eye = torch.eye(3, device=y0.device, dtype=torch.float32).view(1, 3, 3)
    M = eye + 0.8 * torch.tanh(raw[:, :9].view(b, 3, 3))
    bias = 0.3 * torch.tanh(raw[:, 9:12])
    yf = torch.einsum("bij,bjhw->bihw", M, y0.float()) + bias[:, :, None, None]
    if g is not None:
        out = y0.float() + g[:, None, None, None] * (yf - y0.float())
    else:
        out = yf
    return out.clamp(0.0, 1.0)


class GatedStyleHead(nn.Module):
    """Residual-affine MLP with optional scalar per-image gate."""

    def __init__(self, d_in: int, hid: int = 256, use_gate: bool = True):
        super().__init__()
        self.use_gate = bool(use_gate)
        self.style = nn.Sequential(
            nn.Linear(d_in, hid), nn.SiLU(inplace=True), nn.Dropout(0.1),
            nn.Linear(hid, hid // 2), nn.SiLU(inplace=True), nn.Dropout(0.1),
            nn.Linear(hid // 2, 12))
        nn.init.zeros_(self.style[-1].weight)
        nn.init.zeros_(self.style[-1].bias)
        self.gate = None
        self.force_open = False
        if self.use_gate:
            self.gate = nn.Sequential(
                nn.Linear(d_in, 64), nn.SiLU(inplace=True), nn.Linear(64, 1))
            nn.init.zeros_(self.gate[-1].weight)
            nn.init.constant_(self.gate[-1].bias, 4.0)   # ~0.982 open at start
        self.d_in = int(d_in)
        self.hid = int(hid)

    def forward(self, x: torch.Tensor):
        raw = self.style(x)
        if (not self.use_gate) or self.force_open:
            g = x.new_ones(x.shape[0])
        else:
            g = torch.sigmoid(self.gate(x).squeeze(-1))
        return raw, g

    def config(self):
        return {"d_in": self.d_in, "hid": self.hid, "use_gate": self.use_gate}


# ----------------------------------------------------------------------------
# stats
# ----------------------------------------------------------------------------
def _boot_mean(d: np.ndarray, n_boot: int, rng) -> tuple[float, list[float], float]:
    k = len(d)
    if k == 0:
        return float("nan"), [float("nan"), float("nan")], float("nan")
    samp = d[rng.integers(0, k, size=(n_boot, k))].mean(1)
    lo, hi = np.percentile(samp, [2.5, 97.5])
    p = 2.0 * min((samp <= 0).mean(), (samp >= 0).mean())
    return float(d.mean()), [float(lo), float(hi)], float(p)


def stratified_boot(base: np.ndarray, new: np.ndarray, groups: np.ndarray,
                    n_boot: int = 20000, seed: int = 0) -> dict:
    """Paired bootstrap preserving group sizes; returns pooled delta CI/p."""
    rng = np.random.default_rng(seed)
    n = len(base)
    pooled = np.zeros(n_boot)
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        d = new[idx] - base[idx]
        samp = d[rng.integers(0, len(idx), size=(n_boot, len(idx)))].mean(1)
        pooled += samp * (len(idx) / n)
    delta = float((new - base).mean())
    lo, hi = np.percentile(pooled, [2.5, 97.5])
    p = float(2.0 * min((pooled <= 0).mean(), (pooled >= 0).mean()))
    return {"delta": delta, "ci95": [float(lo), float(hi)], "p": p}


def summarize_psnr(base, new, groups, n_boot=20000):
    out = {"pooled": float(new.mean()),
           "vs_base_pooled": stratified_boot(base, new, groups, n_boot),
           "groups": {}}
    for g in ("coral", "uieb", "euvp"):
        idx = np.where(groups == g)[0]
        if len(idx) == 0:
            continue
        rng = np.random.default_rng(1)
        m, ci, p = _boot_mean(new[idx] - base[idx], n_boot, rng)
        out["groups"][g] = {"n": int(len(idx)), "base": float(base[idx].mean()),
                            "new": float(new[idx].mean()),
                            "delta": m, "ci95": ci, "p": p}
    return out


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--npz", type=Path, default=None)
    ap.add_argument("--tag", default="norES")
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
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
    ap.add_argument("--skip-full", action="store_true")
    ap.add_argument("--full-max", type=int, default=0, help="smoke: cap test images")
    ap.add_argument("--full-per-group", type=int, default=0, help="smoke: cap images per group")
    ap.add_argument("--full-feat-crop", action="store_true",
                    help="extract style features from the 256 centre crop of the full image")
    ap.add_argument("--limit-train", type=int, default=0, help="smoke: cap probe-train")
    ap.add_argument("--save-heads", type=Path, default=None)
    ap.add_argument("--load-heads", type=Path, default=None)
    args = ap.parse_args()

    import xbench
    from xbench import parse_name
    from test_crop_compare_full import calculate_psnr
    from train_enh_gpu import EvalPairs
    from train_rgb_v7 import gradient_loss

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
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
    euvp_ids = list(by["euvp"])
    if len(euvp_ids) > args.n_train_euvp:
        sel = sorted(rng.choice(len(euvp_ids), args.n_train_euvp, replace=False))
        euvp_ids = [euvp_ids[j] for j in sel]
    tr_ids = sorted(by["coral"] + by["uieb"] + euvp_ids)
    if args.limit_train:
        tr_ids = tr_ids[:args.limit_train]
    ev_ids = list(range(len(ev)))
    if args.full_max:
        ev_ids = ev_ids[:args.full_max]
    gmap = {"coral": 0, "uieb": 1, "euvp": 2}
    tr_y = np.array([gmap[parse_name(names[i])[0]] for i in tr_ids])
    ev_y = np.array([gmap[parse_name(ev.base.names[i])[0]] for i in ev_ids])
    ev_names = [ev.base.names[i] for i in ev_ids]
    ev_groups = np.array([("coral", "uieb", "euvp")[i] for i in ev_y])

    def collect(ds, ids, keep_img):
        loader = DataLoader(torch.utils.data.Subset(ds, ids), batch_size=args.batch_size,
                            shuffle=False, num_workers=args.workers)
        X, P0, Y0s, GTs = [], [], [], []
        t0 = time.time()
        with torch.inference_mode():
            for bi, (x, gt) in enumerate(loader):
                x = x.to(device); gt = gt.to(device)
                f, y0 = features_and_y0(model, x)
                X.append(f.cpu().numpy())
                P0.append(psnr_per_image(y0.cpu(), gt.cpu()).numpy())
                if keep_img:
                    Y0s.append(y0.half().cpu()); GTs.append(gt.half().cpu())
                if (bi + 1) % 25 == 0:
                    print(f"  [collect {args.tag}] {bi+1}/{len(loader)} ({time.time()-t0:.0f}s)", flush=True)
        out = {"X": np.concatenate(X).astype(np.float32), "p0": np.concatenate(P0)}
        if keep_img:
            out["y0"] = torch.cat(Y0s); out["gt"] = torch.cat(GTs)
        return out

    print(f"[d3] tag={args.tag} ckpt={args.ckpt} probe_train={len(tr_ids)} test={len(ev_ids)}", flush=True)
    dtr = collect(tr, tr_ids, True)
    dev = collect(ev, ev_ids, True)
    Xtr, Xev = dtr["X"], dev["X"]
    xm, xs = Xtr.mean(0), Xtr.std(0) + 1e-8
    head_ckpt = None
    if args.load_heads is not None:
        head_ckpt = torch.load(args.load_heads, map_location="cpu", weights_only=False)
        xm = np.asarray(head_ckpt["xm"], dtype=np.float32)
        xs = np.asarray(head_ckpt["xs"], dtype=np.float32)
        print(f"[d3] loaded heads {list(head_ckpt['methods'].keys())} from {args.load_heads}",
              flush=True)
    Ztr_np = ((Xtr - xm) / xs).astype(np.float32)
    Zev_np = ((Xev - xm) / xs).astype(np.float32)
    del Xtr, Xev
    Ztr = torch.from_numpy(Ztr_np); Zev = torch.from_numpy(Zev_np)
    y0_tr, gt_tr = dtr["y0"], dtr["gt"]
    y0_ev, gt_ev = dev["y0"], dev["gt"]
    p0_ev = dev["p0"].astype(np.float64)

    print(f"[d3] baseline crop test PSNR {p0_ev.mean():.3f} "
          f"(coral {p0_ev[ev_groups=='coral'].mean():.3f}, "
          f"uieb {p0_ev[ev_groups=='uieb'].mean():.3f}, "
          f"euvp {p0_ev[ev_groups=='euvp'].mean():.3f})", flush=True)

    # stratified holdout for model selection
    rng2 = np.random.default_rng(0)
    hold = np.zeros(len(tr_ids), dtype=bool)
    for gi in range(3):
        ids = np.where(tr_y == gi)[0]
        rng2.shuffle(ids)
        hold[ids[:max(1, int(args.holdout_frac * len(ids)))]] = True
    fit_idx = np.where(~hold)[0]; hold_idx = np.where(hold)[0]
    hold_X = Ztr[hold_idx]; hold_y0 = y0_tr[hold_idx]; hold_gt = gt_tr[hold_idx]

    def psnr_eval(head, X, y0, gt, bs=64):
        head.eval()
        ps, gs = [], []
        with torch.no_grad():
            for s in range(0, X.shape[0], bs):
                e = min(X.shape[0], s + bs)
                raw, g = head(X[s:e].to(device))
                out = apply_style(y0[s:e].to(device).float(), raw, g)
                gb = gt[s:e].to(device).float()
                ps.append(psnr_per_image(out, gb).cpu().numpy())
                gs.append(g.float().cpu().numpy())
        return np.concatenate(ps), np.concatenate(gs)

    def train_head(mode: str):
        use_gate = (mode == "gate")
        head = GatedStyleHead(Ztr.shape[1], use_gate=use_gate).to(device)
        opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-3)
        n = len(fit_idx)
        best = (-1e9, None, None, -1)
        t0 = time.time()
        for ep in range(args.epochs):
            if use_gate:
                head.force_open = ep < args.warmup
            head.train()
            perm = torch.randperm(n)
            for s in range(0, n, args.train_batch):
                gi = fit_idx[perm[s:s + args.train_batch].numpy()]
                xb = torch.from_numpy(Ztr_np[gi]).to(device)
                yb = y0_tr[gi].to(device).float()
                gb = gt_tr[gi].to(device).float()
                raw, g = head(xb)
                out = apply_style(yb, raw, g)
                loss = F.l1_loss(out, gb) + 0.1 * gradient_loss(out, gb)
                if use_gate and not head.force_open:
                    loss = loss + args.gate_reg * g.mean()
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                opt.step()
            if ep % 2 == 1 or ep == args.epochs - 1:
                hp, hg = psnr_eval(head, hold_X, hold_y0, hold_gt)
                hm = float(hp.mean())
                if hm > best[0]:
                    best = (hm, {k: v.detach().clone() for k, v in head.state_dict().items()},
                            ep, float(hg.mean()))
                if ep % 10 == 9 or ep >= args.warmup and ep < args.warmup + 3:
                    print(f"  [{args.tag} {mode}] ep{ep+1} holdout {hm:.3f} "
                          f"(best {best[0]:.3f}@{best[2]+1}) gate_mean={hg.mean():.3f} "
                          f"({time.time()-t0:.0f}s)", flush=True)
        if best[1] is not None:
            head.load_state_dict(best[1])
        # test crop
        tps, tgs = psnr_eval(head, Zev, y0_ev, gt_ev)
        res = summarize_psnr(p0_ev, tps.astype(np.float64), ev_groups)
        res.update({
            "holdout_best_psnr": float(best[0]),
            "holdout_best_ep": int(best[2]) if best[2] is not None else -1,
            "gate": {
                g: {"mean": float(tgs[ev_groups == g].mean()),
                    "median": float(np.median(tgs[ev_groups == g])),
                    "frac_open_(>0.5)": float((tgs[ev_groups == g] > 0.5).mean()),
                    "frac_closed_(<0.1)": float((tgs[ev_groups == g] < 0.1).mean())}
                for g in ("coral", "uieb", "euvp")},
            "secs": round(time.time() - t0, 1),
        })
        print(f"[d3] {args.tag} {mode:4s} test {res['pooled']:.3f} "
              f"vs_base {res['vs_base_pooled']['delta']:+.4f} "
              f"CI[{res['vs_base_pooled']['ci95'][0]:+.4f},{res['vs_base_pooled']['ci95'][1]:+.4f}] "
              f"github={res['gate']} ({res['secs']:.0f}s)", flush=True)
        return head, res, tps, tgs

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    if head_ckpt is not None:
        methods = list(head_ckpt["methods"].keys())
    result = {
        "tag": args.tag, "ckpt": str(args.ckpt), "crop": args.crop,
        "probe_train": len(tr_ids), "test": len(ev_ids),
        "config": {"epochs": args.epochs, "warmup": args.warmup, "lr": args.lr,
                   "gate_reg": args.gate_reg, "seed": args.seed, "hid": 256,
                   "n_train_euvp": args.n_train_euvp},
        "loaded_heads": str(args.load_heads) if args.load_heads is not None else None,
        "baseline_crop": {
            "psnr": float(p0_ev.mean()),
            "groups": {g: float(p0_ev[ev_groups == g].mean())
                       for g in ("coral", "uieb", "euvp")}},
        "methods": {},
    }
    heads = {}
    test_arrays = {"base_crop": p0_ev}
    for mode in methods:
        if head_ckpt is not None:
            head = GatedStyleHead(Ztr.shape[1], use_gate=(mode == "gate")).to(device)
            head.load_state_dict(head_ckpt["methods"][mode])
            head.force_open = False
            tps, tgs = psnr_eval(head, Zev, y0_ev, gt_ev)
            res = summarize_psnr(p0_ev, tps.astype(np.float64), ev_groups)
            res.update({
                "loaded": True,
                "gate": {
                    g: {"mean": float(tgs[ev_groups == g].mean()),
                        "median": float(np.median(tgs[ev_groups == g])),
                        "frac_open_(>0.5)": float((tgs[ev_groups == g] > 0.5).mean()),
                        "frac_closed_(<0.1)": float((tgs[ev_groups == g] < 0.1).mean())}
                    for g in ("coral", "uieb", "euvp")},
            })
            print(f"[d3] {args.tag} {mode:4s} (loaded) test {res['pooled']:.3f} "
                  f"vs_base {res['vs_base_pooled']['delta']:+.4f}", flush=True)
        else:
            head, res, tps, tgs = train_head(mode)
        heads[mode] = head
        result["methods"][mode] = res
        test_arrays[f"{mode}_crop"] = tps.astype(np.float64)
        test_arrays[f"{mode}_gate"] = tgs.astype(np.float32)
        if "gate" in result["methods"] and "mlp" in result["methods"]:
            result["gate_vs_mlp"] = stratified_boot(
                test_arrays["mlp_crop"], test_arrays["gate_crop"], ev_groups)
            # oracle gate over the two heads (upper bound of perfect routing)
            oracle = np.maximum(test_arrays["base_crop"], test_arrays["gate_crop"])
            result["oracle_gate_upper"] = summarize_psnr(
                test_arrays["base_crop"], oracle, ev_groups)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")

    if args.save_heads is not None and head_ckpt is None:
        args.save_heads.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "methods": {m: {k: v.detach().cpu() for k, v in h.state_dict().items()}
                        for m, h in heads.items()},
            "xm": xm, "xs": xs, "d_in": int(Ztr.shape[1]), "hid": 256,
        }, args.save_heads)
        print(f"[d3] saved heads {args.save_heads}", flush=True)

    # ---------------- full-image protocol ----------------
    if not args.skip_full:
        print(f"[d3] full-image eval start ({args.tag})", flush=True)
        t0 = time.time()
        files = sorted(p.name for p in (args.data / "test" / "input").iterdir() if p.is_file())
        sel = []
        for f in files:
            g = parse_name(f)[0]
            if g in ("coral", "uieb", "euvp"):
                sel.append((g, f))
        if args.full_max:
            sel = sel[:args.full_max]
        if args.full_per_group:
            cnt = collections.Counter(); sel2 = []
            for g, f in sel:
                if cnt[g] < args.full_per_group:
                    sel2.append((g, f)); cnt[g] += 1
            sel = sel2
        full = {k: [] for k in ["base"] + list(heads.keys())}
        full_gate = {k: [] for k in heads.keys() if k == "gate"}
        full_groups = []
        for i, (g, fname) in enumerate(sel, 1):
            a_np, b_np = xbench.prepare(args.data / "test" / "input" / fname,
                                        args.data / "test" / "target" / fname,
                                        "full", args.crop)
            h, w = a_np.shape[:2]
            a_p, b_p = xbench.pad_to(a_np), xbench.pad_to(b_np)
            x = xbench.to_tensor(a_p).unsqueeze(0).to(device)
            tgt = xbench.to_tensor(b_p).unsqueeze(0).to(device)
            with torch.inference_mode():
                f, y0 = features_and_y0(model, x)
                if args.full_feat_crop:
                    minh = min(h, w)
                    if minh < args.crop:
                        sc = args.crop / minh
                        im = Image.fromarray((a_np * 255).astype(np.uint8)).resize(
                            (int(round(w * sc)), int(round(h * sc))), Image.BICUBIC)
                        arr = np.asarray(im).astype(np.float32) / 255.0
                        hh, ww = arr.shape[:2]
                    else:
                        arr, hh, ww = a_np, h, w
                    top, left = (hh - args.crop) // 2, (ww - args.crop) // 2
                    cc = arr[top:top + args.crop, left:left + args.crop]
                    xc = xbench.to_tensor(cc).unsqueeze(0).to(device)
                    f, _ = features_and_y0(model, xc)
            feats_std = ((f.cpu().numpy() - xm) / xs).astype(np.float32)
            Xb = torch.from_numpy(feats_std).to(device)
            base_p = calculate_psnr(y0[:, :, :h, :w], tgt[:, :, :h, :w])
            full["base"].append(base_p)
            for m, head in heads.items():
                head.eval()
                with torch.no_grad():
                    raw, gv = head(Xb)
                    out = apply_style(y0, raw, gv)
                full[m].append(calculate_psnr(out[:, :, :h, :w], tgt[:, :, :h, :w]))
                if m == "gate":
                    full_gate["gate"].append(float(gv.item()))
            full_groups.append(g)
            if i % 100 == 0:
                print(f"  [full {args.tag}] {i}/{len(sel)} ({time.time()-t0:.0f}s)", flush=True)
        full_groups = np.array(full_groups)
        fb = np.array(full["base"], dtype=np.float64)
        fres = {"n": len(sel), "feat_crop": bool(args.full_feat_crop), "baseline": {
            "psnr": float(fb.mean()),
            "groups": {g: float(fb[full_groups == g].mean()) for g in ("coral", "uieb", "euvp")}},
            "methods": {}}
        for m in heads:
            fm = np.array(full[m], dtype=np.float64)
            entry = summarize_psnr(fb, fm, full_groups)
            if m == "gate":
                gv = np.array(full_gate["gate"])
                entry["gate"] = {
                    g: {"mean": float(gv[full_groups == g].mean()),
                        "frac_open_(>0.5)": float((gv[full_groups == g] > 0.5).mean())}
                    for g in ("coral", "uieb", "euvp")}
            fres["methods"][m] = entry
            test_arrays[f"full_{m}"] = fm
        test_arrays["full_base"] = fb
        test_arrays["full_groups"] = full_groups
        if "gate" in heads and "mlp" in heads:
            fm_mlp = np.array(full["mlp"], dtype=np.float64)
            fm_gate = np.array(full["gate"], dtype=np.float64)
            fres["gate_vs_mlp"] = stratified_boot(fm_mlp, fm_gate, full_groups)
        result["full"] = fres
        print(f"[d3] full done ({time.time()-t0:.0f}s) base={fb.mean():.3f} "
              f"methods={ {m: round(fres['methods'][m]['pooled'],3) for m in heads} }", flush=True)
        args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")

    # ---------------- per-image dump ----------------
    if args.npz:
        save = {"groups": ev_groups, "names": np.array(ev_names)}
        for k, v in test_arrays.items():
            save[k] = np.asarray(v)
        args.npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.npz, **save)
        print(f"[d3] saved {args.npz}", flush=True)
    print(f"[d3] saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
