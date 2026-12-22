"""Stage A2 screen: output-side global residual affine head on frozen NORES.

For each image (full resolution, official protocol):
  y0 = NORES output = model(x)  (base RGBEnhancerV7 + frozen FineSSM colour matrix)
  features: enc1/enc2/enc3 global mean+std (448) + FineSSM colour feature c
            mean+std (96) + x mean/std (6) + y0 mean/std (6) = 556 dims
  exact global-affine sufficient statistics for MSE against GT:
      Szz = E[z z^T] (z = [y0; 1], 4x4), Sgz = E[g z^T] (3x4), g2 = E[g^T g]
  => for any affine A (3x4): exact MSE(A) = Tr(A Szz A^T) - 2<A, Sgz> + g2
     (PSNR = 10 log10(1/MSE), metric aligned; clamping ignored in the loss but
     final test PSNR is recomputed with the real clamped output).

Head: MLP(features -> 12 [+ gate]) with zero-initialised last layer, so at step 0
A = [I, 0] and the output equals y0 exactly (step-0 equivalent).
  M = I + 0.5*tanh(raw9), b = 0.25*tanh(raw3)   (optional gate g in (0,1))

Screen protocol:
  1. cache features + moments for a stratified train subset (default 600/300/250
     euvp/uieb/coral) and the Stage-A test subset (all coral, all uieb, 120 euvp
     seed 42).
  2. split train subset per group into fit/holdout; train variants
     {mse, pmse} x {plain, gated} x wd {1e-4, 1e-3}; select on holdout with a
     test-distribution-weighted mean PSNR and an EUVP guardrail.
  3. re-run the chosen head on the real test subset with forward passes, clamp,
     and report actual per-image PSNR vs baseline.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import xbench  # noqa: E402
from test_crop_compare_full import calculate_psnr  # noqa: E402

GROUP_ORDER = ("coral", "uieb", "euvp")
TEST_WEIGHTS = {"coral": 74.0 / 1352.0, "uieb": 89.0 / 1352.0, "euvp": 1189.0 / 1352.0}


def group_of(name: str):
    if name.startswith("euvp"):
        return "euvp"
    if name.startswith("uieb"):
        return "uieb"
    if name.startswith("video"):
        return "coral"
    return None


def list_pairs(root: Path, split: str):
    inp, tgt = root / split / "input", root / split / "target"
    out = {g: [] for g in GROUP_ORDER}
    for p in sorted(inp.iterdir()):
        if not p.is_file():
            continue
        g = group_of(p.name)
        if g is not None and (tgt / p.name).exists():
            out[g].append(p.name)
    return out


def pick_train(root: Path, args):
    by = list_pairs(root, "train")
    rng = np.random.default_rng(args.seed)
    caps = {"coral": args.train_coral, "uieb": args.train_uieb, "euvp": args.train_euvp}
    sel = []
    for g in GROUP_ORDER:
        ns = by[g]
        if caps[g] and len(ns) > caps[g]:
            ns = sorted(rng.choice(ns, caps[g], replace=False).tolist())
        sel += [(g, n) for n in ns]
    return sel


def pick_test(root: Path, args):
    by = list_pairs(root, "test")
    rng = np.random.default_rng(42)
    caps = {"coral": args.test_coral, "uieb": args.test_uieb, "euvp": args.test_euvp}
    sel = []
    for g in GROUP_ORDER:
        ns = by[g]
        if caps[g] and len(ns) > caps[g]:
            ns = sorted(rng.choice(ns, caps[g], replace=False).tolist())
        sel += [(g, n) for n in ns]
    return sel


class GlobalAffineHead(nn.Module):
    def __init__(self, d_in: int, hid: int = 128, use_gate: bool = False):
        super().__init__()
        self.use_gate = use_gate
        self.net = nn.Sequential(
            nn.Linear(d_in, hid), nn.SiLU(inplace=True),
            nn.Linear(hid, 12 + (1 if use_gate else 0)),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        if use_gate:
            # start around g=0.88; step-0 output still exact because affine raw = 0
            with torch.no_grad():
                self.net[-1].bias[12] = 2.0
        eye = torch.eye(3)
        self.register_buffer("eye", eye)

    def affine(self, z: torch.Tensor):
        raw = self.net(z)
        b = raw.shape[0]
        m = self.eye.unsqueeze(0) + 0.5 * torch.tanh(raw[:, :9].view(b, 3, 3))
        bias = 0.25 * torch.tanh(raw[:, 9:12])
        if self.use_gate:
            g = torch.sigmoid(raw[:, 12])
            m = self.eye.unsqueeze(0) + g[:, None, None] * (m - self.eye.unsqueeze(0))
            bias = g[:, None] * bias
        return torch.cat([m, bias.unsqueeze(-1)], dim=-1)  # B,3,4


def moment_mse(a4: torch.Tensor, szz: torch.Tensor, sgz: torch.Tensor,
               g2: torch.Tensor) -> torch.Tensor:
    t1 = torch.einsum("bij,bjk,bik->b", a4, szz, a4)
    t2 = torch.einsum("bij,bij->b", a4, sgz)
    # moments sum over the 3 channels per pixel; MSE averages over 3*H*W elements
    return (t1 - 2.0 * t2 + g2) / 3.0


def base_mse(szz, sgz, g2):
    return moment_mse(torch.cat([torch.eye(3, dtype=szz.dtype).expand(szz.shape[0], 3, 3),
                                 torch.zeros(szz.shape[0], 3, 1, dtype=szz.dtype)], -1),
                      szz, sgz, g2)


def psnr_from_mse(mse: torch.Tensor) -> torch.Tensor:
    return 10.0 * torch.log10(1.0 / mse.clamp_min(1e-12))


def capture_features(model, x: torch.Tensor):
    """One forward: returns y0 [1,3,Hp,Wp] and pooled feature vector [D]."""
    box = {}

    def _hook(name):
        def fn(_m, _i, o):
            box[name] = o.detach()
        return fn

    h1 = model.net.enc1.register_forward_hook(_hook("e1"))
    h2 = model.net.enc2.register_forward_hook(_hook("e2"))
    h3 = model.net.enc3.register_forward_hook(_hook("e3"))
    hc = model.col_head.register_forward_hook(lambda m, i, o: box.__setitem__("c", i[0].detach()))
    try:
        with torch.inference_mode():
            y0 = model(x).clamp(0.0, 1.0)
            parts = []
            for k in ("e1", "e2", "e3", "c"):
                t = box[k].float()
                parts.append(t.mean(dim=(2, 3)).reshape(-1))
                parts.append(t.std(dim=(2, 3), unbiased=False).reshape(-1))
            parts.append(x.float().mean(dim=(2, 3)).reshape(-1))
            parts.append(x.float().std(dim=(2, 3), unbiased=False).reshape(-1))
            parts.append(y0.float().mean(dim=(2, 3)).reshape(-1))
            parts.append(y0.float().std(dim=(2, 3), unbiased=False).reshape(-1))
            feat = torch.cat(parts)
    finally:
        for h in (h1, h2, h3, hc):
            h.remove()
    return y0, feat


def moments(y0c: torch.Tensor, gt: torch.Tensor):
    y = y0c.detach().float().reshape(3, -1).cpu().double()
    g = gt.detach().float().reshape(3, -1).cpu().double()
    n = y.shape[1]
    z = torch.cat([y, torch.ones(1, n, dtype=y.dtype, device=y.device)], dim=0)
    szz = (z @ z.t()) / n
    sgz = (g @ z.t()) / n
    g2 = (g * g).sum(dim=0).mean()
    return szz.cpu(), sgz.cpu(), g2.cpu()


def extract_split(model, root, sel, device, split_name, log_every=40):
    names, groups = [], []
    feats, szzs, sgzs, g2s = [], [], [], []
    t0 = time.time()
    for k, (g, fname) in enumerate(sel, 1):
        a_np, b_np = xbench.prepare(root / "input" / fname, root / "target" / fname,
                                    "full", 256)
        h, w = a_np.shape[:2]
        a_p, b_p = xbench.pad_to(a_np), xbench.pad_to(b_np)
        x = xbench.to_tensor(a_p).unsqueeze(0).to(device)
        gt = xbench.to_tensor(b_p).unsqueeze(0).to(device)[:, :, :h, :w]
        y0, feat = capture_features(model, x)
        y0c = y0[:, :, :h, :w]
        szz, sgz, g2 = moments(y0c, gt)
        names.append(fname)
        groups.append(g)
        feats.append(feat.cpu().numpy())
        szzs.append(szz.numpy())
        sgzs.append(sgz.numpy())
        g2s.append(float(g2))
        if k % log_every == 0:
            el = time.time() - t0
            print(f"  [{split_name}] {k}/{len(sel)} {el:.0f}s ({el/k:.2f}s/img) "
                  f"eta {el/k*(len(sel)-k):.0f}s", flush=True)
    out = {
        "names": names, "groups": groups,
        "feats": np.asarray(feats, dtype=np.float32),
        "szz": np.asarray(szzs, dtype=np.float64),
        "sgz": np.asarray(sgzs, dtype=np.float64),
        "g2": np.asarray(g2s, dtype=np.float64),
    }
    return out


def eval_head_on_moments(state_dict, norm_mu, norm_sd, cfg, feats, szz, sgz, g2,
                         groups, device="cpu"):
    head = GlobalAffineHead(feats.shape[1], hid=cfg["hid"], use_gate=cfg["use_gate"])
    head.load_state_dict(state_dict)
    head.eval().to(device)
    def _t(o, dt):
        if isinstance(o, torch.Tensor):
            return o.detach().to(device=device, dtype=dt)
        return torch.as_tensor(np.asarray(o), device=device, dtype=dt)

    z = _t((np.asarray(feats, dtype=np.float32) - norm_mu) / norm_sd, torch.float32)
    szz_t = _t(szz, torch.float64)
    sgz_t = _t(sgz, torch.float64)
    g2_t = _t(g2, torch.float64)
    with torch.no_grad():
        a4 = head.affine(z).double()
        mse = moment_mse(a4, szz_t, sgz_t, g2_t)
    psnr = psnr_from_mse(mse).cpu().numpy()
    grp = np.asarray(groups)
    per = {g: float(psnr[grp == g].mean()) for g in GROUP_ORDER}
    sel = sum(TEST_WEIGHTS[g] * per[g] for g in GROUP_ORDER)
    a4_np = a4.cpu().numpy()
    return {"pooled_sample": float(np.mean(psnr)), "groups": per,
            "sel_metric": float(sel), "a4": a4_np}


def evaluate_state(state, hs, mu, sd, cfg, hold, base_hold):
    r = eval_head_on_moments(state, mu, sd, cfg,
                             hold["feats"], hold["szz"], hold["sgz"], hold["g2"],
                             hold["groups"])
    deltas = {g: r["groups"][g] - base_hold[g] for g in GROUP_ORDER}
    r["deltas"] = deltas
    r["guardrail_ok"] = bool(deltas["euvp"] >= -0.01)
    return r


def train_variant(feat_fit, mom_fit, y_fit, feat_hold, mom_hold, y_hold,
                  base_hold, cfg, wd, weights_fit, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    mu = feat_fit.mean(0)
    sd = feat_fit.std(0) + 1e-6
    zf = torch.from_numpy((feat_fit - mu) / sd).float()
    zh = torch.from_numpy((feat_hold - mu) / sd).float()
    head = GlobalAffineHead(feat_fit.shape[1], hid=cfg["hid"],
                            use_gate=cfg["use_gate"])
    opt = torch.optim.AdamW(head.parameters(), lr=cfg["lr"], weight_decay=wd)
    bs = 256
    n = len(zf)
    best = {"metric": -1e9, "state": None, "epoch": -1, "res": None}
    patience, wait = 30, 0
    szz_f = mom_fit["szz"].float()
    sgz_f = mom_fit["sgz"].float()
    g2_f = mom_fit["g2"].float()
    w_f = mom_fit["w"].float() if mom_fit.get("weighted") else None
    for ep in range(cfg["epochs"]):
        head.train()
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            z = zf[idx]
            a4 = head.affine(z)
            mse = moment_mse(a4, szz_f[idx], sgz_f[idx], g2_f[idx])
            loss = (mse * w_f[idx]).mean() if w_f is not None else mse.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 5.0)
            opt.step()
            tot += float(loss.item()) * len(idx)
        if (ep + 1) % 2 == 0 or ep == cfg["epochs"] - 1:
            res = eval_head_on_moments(head.state_dict(), mu, sd, cfg,
                                       feat_hold, mom_hold["szz"],
                                       mom_hold["sgz"], mom_hold["g2"], y_hold)
            deltas = {g: res["groups"][g] - base_hold[g] for g in GROUP_ORDER}
            ok = deltas["euvp"] >= -0.01
            score = res["sel_metric"] if ok else res["sel_metric"] - 10.0
            if score > best["metric"]:
                best = {"metric": score, "state": copy.deepcopy(head.state_dict()),
                        "epoch": ep + 1, "res": res, "deltas": deltas,
                        "guardrail_ok": ok}
                wait = 0
            else:
                wait += 2
                if wait >= patience:
                    break
    return best, mu, sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, default=Path("runs/F_nores/best.pt"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--npz", type=Path, default=None)
    ap.add_argument("--save-heads", type=Path, default=None)
    ap.add_argument("--cache", type=Path, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-euvp", type=int, default=600)
    ap.add_argument("--train-uieb", type=int, default=300)
    ap.add_argument("--train-coral", type=int, default=250)
    ap.add_argument("--test-euvp", type=int, default=120)
    ap.add_argument("--test-uieb", type=int, default=0)
    ap.add_argument("--test-coral", type=int, default=0)
    ap.add_argument("--holdout-frac", type=float, default=0.15)
    ap.add_argument("--hid", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--limit-train", type=int, default=0, help="smoke cap")
    ap.add_argument("--limit-test", type=int, default=0, help="smoke cap")
    ap.add_argument("--skip-test-forward", action="store_true")
    args = ap.parse_args()

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available())
                          else "cpu")
    root = args.data
    train_sel = pick_train(root, args)
    test_sel = pick_test(root, args)
    if args.limit_train:
        train_sel = train_sel[:args.limit_train]
    if args.limit_test:
        test_sel = test_sel[:args.limit_test]
    print(f"[a2] train={len(train_sel)} test={len(test_sel)} device={device}", flush=True)

    model, meta, kwargs, n_param, domains = xbench.load_model(args.ckpt, device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    print(f"[a2] ckpt={args.ckpt} params={n_param/1e6:.3f}M film={meta.get('film_mode')}",
          flush=True)

    t0 = time.time()
    tr = extract_split(model, root / "train", train_sel, device, "train")
    te = extract_split(model, root / "test", test_sel, device, "test")
    print(f"[a2] cache done in {time.time()-t0:.0f}s feat_dim={tr['feats'].shape[1]}",
          flush=True)

    # ------------------------------------------------------------------
    # train / holdout split within cached train subset
    # ------------------------------------------------------------------
    rng = np.random.default_rng(args.seed)
    tr_grp = np.asarray(tr["groups"])
    hold_mask = np.zeros(len(tr_grp), dtype=bool)
    for g in GROUP_ORDER:
        ids = np.where(tr_grp == g)[0]
        rng.shuffle(ids)
        hold_mask[ids[:max(1, int(round(args.holdout_frac * len(ids))))]] = True
    fit = ~hold_mask
    print(f"[a2] fit={int(fit.sum())} hold={int(hold_mask.sum())} "
          f"by_group_hold={ {g: int((hold_mask & (tr_grp==g)).sum()) for g in GROUP_ORDER} }",
          flush=True)

    def sub(d, mask):
        return {k: (v[mask] if isinstance(v, np.ndarray) else
                    ([x for x, m in zip(v, mask) if m])) for k, v in d.items()}

    tr_fit, tr_hold = sub(tr, fit), sub(tr, hold_mask)
    base_fit = base_mse(torch.from_numpy(tr_fit["szz"]), torch.from_numpy(tr_fit["sgz"]),
                        torch.from_numpy(tr_fit["g2"])).numpy()
    base_hold_mse = base_mse(torch.from_numpy(tr_hold["szz"]),
                             torch.from_numpy(tr_hold["sgz"]),
                             torch.from_numpy(tr_hold["g2"])).numpy()
    base_hold_psnr = psnr_from_mse(torch.from_numpy(base_hold_mse)).numpy()
    hg = np.asarray(tr_hold["groups"])
    base_hold = {g: float(base_hold_psnr[hg == g].mean()) for g in GROUP_ORDER}
    base_hold_pooled_sel = sum(TEST_WEIGHTS[g] * base_hold[g] for g in GROUP_ORDER)
    print(f"[a2] holdout base weighted={base_hold_pooled_sel:.4f} "
          f"groups={ {g: round(v, 4) for g, v in base_hold.items()} }", flush=True)

    mom_fit_plain = {"szz": torch.from_numpy(tr_fit["szz"]), "sgz": torch.from_numpy(tr_fit["sgz"]),
                     "g2": torch.from_numpy(tr_fit["g2"]), "weighted": False}
    w_pmse = 1.0 / (base_fit + 0.002)
    w_pmse = np.clip(w_pmse / w_pmse.mean(), 0.2, 4.0)
    mom_fit_pmse = dict(mom_fit_plain)
    mom_fit_pmse["weighted"] = True
    mom_fit_pmse["w"] = torch.from_numpy(w_pmse.astype(np.float32))
    mom_hold = {"szz": torch.from_numpy(tr_hold["szz"]), "sgz": torch.from_numpy(tr_hold["sgz"]),
                "g2": torch.from_numpy(tr_hold["g2"])}

    variants = [("mse", False, "mse"), ("pmse", False, "pmse"),
                ("gated_mse", True, "mse"), ("gated_pmse", True, "pmse")]
    table = []
    cands = []
    for name, use_gate, mom_kind in variants:
        for wd in (1e-4, 1e-3):
            cfg = {"hid": args.hid, "use_gate": use_gate, "lr": args.lr,
                   "epochs": args.epochs}
            mom_f = mom_fit_pmse if mom_kind == "pmse" else mom_fit_plain
            best, mu, sd = train_variant(
                tr_fit["feats"], mom_f, tr_fit["groups"], tr_hold["feats"], mom_hold,
                tr_hold["groups"], base_hold, cfg, wd,
                mom_f.get("w"), seed=args.seed)
            row = {"variant": name, "wd": wd, "best_epoch": best["epoch"],
                   "holdout_sel": best["metric"],
                   "holdout_groups": best["res"]["groups"],
                   "holdout_deltas": best["deltas"],
                   "guardrail_ok": best["guardrail_ok"]}
            table.append(row)
            print(f"[a2] {name:12s} wd={wd:g} ep={best['epoch']:3d} "
                  f"hold_sel={best['metric']:.4f} (base {base_hold_pooled_sel:.4f}) "
                  f"d_coral={best['deltas']['coral']:+.3f} d_uieb={best['deltas']['uieb']:+.3f} "
                  f"d_euvp={best['deltas']['euvp']:+.3f} ok={best['guardrail_ok']}",
                  flush=True)
            cands.append({**row, "state": best["state"], "mu": np.asarray(mu, dtype=np.float32),
                           "sd": np.asarray(sd, dtype=np.float32),
                          "cfg": cfg})

    # choose: guardrail-passing, highest holdout_sel; fallback overall best
    passing = [c for c in cands if c["guardrail_ok"]]
    chosen = max(passing or cands, key=lambda c: c["holdout_sel"])
    print(f"[a2] CHOSEN variant={chosen['variant']} wd={chosen['wd']} "
          f"hold_sel={chosen['holdout_sel']:.4f} base {base_hold_pooled_sel:.4f}", flush=True)

    # ------------------------------------------------------------------
    # oracle per-image global affine (reference upper bound) on test moments
    # ------------------------------------------------------------------
    szz_np, sgz_np, g2_np = te["szz"], te["sgz"], te["g2"]
    orc_psnr = []
    for i in range(len(szz_np)):
        s = szz_np[i] + 1e-9 * np.eye(4)
        a = sgz_np[i] @ np.linalg.inv(s)
        A = torch.from_numpy(a).unsqueeze(0)
        mse = float(moment_mse(A, torch.from_numpy(szz_np[i:i+1]),
                               torch.from_numpy(sgz_np[i:i+1]),
                               torch.from_numpy(g2_np[i:i+1]))[0])
        orc_psnr.append(10.0 * np.log10(1.0 / max(mse, 1e-12)))
    orc_psnr = np.asarray(orc_psnr)
    teg = np.asarray(te["groups"])
    print("[a2] test oracle per-image affine (moments, unclamped) pooled={:.4f} {}".format(
        orc_psnr.mean(), {g: round(float(orc_psnr[teg == g].mean()), 4) for g in GROUP_ORDER}),
        flush=True)

    # test moment-prediction (unclamped) for the chosen head
    tes = eval_head_on_moments(chosen["state"], chosen["mu"], chosen["sd"], chosen["cfg"],
                               te["feats"], te["szz"], te["sgz"], te["g2"], te["groups"])
    base_te = psnr_from_mse(base_mse(torch.from_numpy(te["szz"]),
                                     torch.from_numpy(te["sgz"]),
                                     torch.from_numpy(te["g2"]))).numpy()
    print("[a2] test moments base pooled={:.4f} {} | head pooled={:.4f} {}".format(
        base_te.mean(), {g: round(float(base_te[teg == g].mean()), 3) for g in GROUP_ORDER},
        tes["pooled_sample"],
        {g: round(v, 3) for g, v in tes["groups"].items()}), flush=True)

    # ------------------------------------------------------------------
    # real forward test on chosen head (clamp, exact PSNR)
    # ------------------------------------------------------------------
    test_out = {"moments_base": {"pooled": float(base_te.mean()),
                                 "groups": {g: float(base_te[teg == g].mean())
                                            for g in GROUP_ORDER}},
                "moments_head": {"pooled": tes["pooled_sample"],
                                 "groups": tes["groups"]},
                "oracle_affine_moments": {
                    "pooled": float(orc_psnr.mean()),
                    "groups": {g: float(orc_psnr[teg == g].mean()) for g in GROUP_ORDER}},
                "chosen": {k: chosen[k] for k in
                           ("variant", "wd", "best_epoch", "holdout_sel",
                            "holdout_groups", "holdout_deltas", "guardrail_ok")}}
    if not args.skip_test_forward:
        head = GlobalAffineHead(te["feats"].shape[1], hid=chosen["cfg"]["hid"],
                                use_gate=chosen["cfg"]["use_gate"])
        head.load_state_dict(chosen["state"])
        head.eval().to(device)
        mu = torch.from_numpy(chosen["mu"]).float().to(device)
        sd = torch.from_numpy(chosen["sd"]).float().to(device)
        ps_base, ps_new = [], []
        a4_rows = []
        t1 = time.time()
        for k, (g, fname) in enumerate(test_sel, 1):
            a_np, b_np = xbench.prepare(root / "test" / "input" / fname,
                                        root / "test" / "target" / fname,
                                        "full", 256)
            h, w = a_np.shape[:2]
            a_p, b_p = xbench.pad_to(a_np), xbench.pad_to(b_np)
            x = xbench.to_tensor(a_p).unsqueeze(0).to(device)
            gt = xbench.to_tensor(b_p).unsqueeze(0).to(device)[:, :, :h, :w]
            y0, feat = capture_features(model, x)
            y0c = y0[:, :, :h, :w]
            with torch.inference_mode():
                a4 = head.affine(((feat.unsqueeze(0) - mu) / sd).to(device))
                a_mat, a_bias = a4[0, :, :3], a4[0, :, 3]
                y = (torch.einsum("ij,jhw->ihw", a_mat, y0c[0].float())
                     + a_bias[:, None, None]).clamp(0.0, 1.0).unsqueeze(0)
            ps_base.append(float(calculate_psnr(y0c, gt)))
            ps_new.append(float(calculate_psnr(y, gt)))
            a4_rows.append(a4[0].detach().cpu().numpy())
            if k % 40 == 0:
                el = time.time() - t1
                print(f"  [test] {k}/{len(test_sel)} {el:.0f}s eta {el/k*(len(test_sel)-k):.0f}s",
                      flush=True)
        ps_base = np.asarray(ps_base)
        ps_new = np.asarray(ps_new)
        def s(arr):
            return {"pooled": float(arr.mean()),
                    "groups": {g: float(arr[teg == g].mean()) for g in GROUP_ORDER}}
        test_out["actual"] = {"base": s(ps_base), "head": s(ps_new),
                              "delta": s(ps_new - ps_base)}
        print(f"[a2] TEST actual base={ps_base.mean():.4f} "
              f"{ {g: round(float(ps_base[teg==g].mean()),3) for g in GROUP_ORDER} } "
              f"head={ps_new.mean():.4f} "
              f"{ {g: round(float(ps_new[teg==g].mean()),3) for g in GROUP_ORDER} } "
              f"delta={ps_new.mean()-ps_base.mean():+.4f}", flush=True)
    else:
        ps_base = ps_new = None
        a4_rows = None

    result = {
        "config": {"ckpt": str(args.ckpt), "device": str(device),
                   "train_counts": {g: int((tr_grp == g).sum()) for g in GROUP_ORDER},
                   "test_counts": {g: int((teg == g).sum()) for g in GROUP_ORDER},
                   "fit": int(fit.sum()), "holdout": int(hold_mask.sum()),
                   "hid": args.hid, "epochs": args.epochs, "lr": args.lr,
                   "seed": args.seed, "holdout_frac": args.holdout_frac},
        "holdout_base": {"sel": float(base_hold_pooled_sel), "groups": base_hold},
        "holdout_table": table,
        "chosen": test_out["chosen"],
        "test": test_out,
        "elapsed_s": round(time.time() - t0, 1),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")

    if args.cache:
        torch.save({"train": tr, "test": te}, args.cache)
        print(f"[a2] cache -> {args.cache}", flush=True)
    if args.save_heads:
        torch.save({"state_dict": chosen["state"], "mu": chosen["mu"], "sd": chosen["sd"],
                    "cfg": chosen["cfg"], "variant": chosen["variant"], "wd": chosen["wd"]},
                   args.save_heads)
        print(f"[a2] head -> {args.save_heads}", flush=True)
    if args.npz and ps_base is not None:
        np.savez(args.npz, names=np.asarray(te["names"]),
                 groups=np.asarray(te["groups"]),
                 psnr_base=ps_base, psnr_head=ps_new,
                 a4=np.asarray(a4_rows, dtype=np.float32))
        print(f"[a2] npz -> {args.npz}", flush=True)
    print(f"[a2] done in {time.time()-t0:.0f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
