"""Refit the P14 style-head stack + domain gate on a new backbone (staged v2).

Replicates the P14 training recipe (probe-train = all train coral + UIEB +
1600 sampled EUVP; 10% stratified holdout; full-image cache; heads trained on
random 256 crops with L1 + 0.1 grad; holdout full-image PSNR selection) and the
5-seed frozen-feature DomainClf gate, but extracts features/y0 with --ckpt
(e.g. runs/F_STAGED2/best.pt) instead of the original NORES model.

Components reproduced:
  mlp42  : GatedStyleHead(256) seed 42                 (D3v2)
  mlp123 : GatedStyleHead(256) seed 123                (D3v2 s123)
  wide   : GatedStyleHead(hid=512) seed 42+500         (D4)
  pca    : LowRankStyleHead(k=8) seed 42+600           (D4)
  mse    : mlp42 warm-start, 8 ep MSE finetune lr 2e-4 (D5)
  neg    : sample-weighted head (OOF delta > 0.02 ? 1 : 0.25), 40 ep (P9)
  gate   : 5-seed DomainClf ensemble, 60 ep, pdom>=tau (D6/P14)
Final P14 pipeline: hflip TTA y0 -> 5-head ensemble raw
  [neg, mlp123, wide, pca, mse] -> apply_style where pdom >= tau.

Evaluates on full-res 1352 test and saves per-image arrays + heads checkpoint.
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
from probe_gated_style import GatedStyleHead, apply_style, features_and_y0  # noqa: E402
from probe_gated_style_full import batch_crops, psnr_on_full  # noqa: E402
from probe_gated_style_full2 import DomainClf  # noqa: E402
from probe_style_extra import LowRankStyleHead  # noqa: E402
from probe_style_v2 import raw_matrix  # noqa: E402
from test_crop_compare_full import calculate_ssim  # noqa: E402
from train_rgb_v7 import gradient_loss  # noqa: E402
from xbench import parse_name  # noqa: E402


def load_pair(root: Path, split: str, fname: str):
    a = Image.open(root / split / "input" / fname).convert("RGB")
    b = Image.open(root / split / "target" / fname).convert("RGB")
    if a.size != b.size:
        b = b.resize(a.size, Image.BICUBIC)
    return (np.asarray(a, dtype=np.float32) / 255.0,
            np.asarray(b, dtype=np.float32) / 255.0)


def pad_arr(arr: np.ndarray, m: int = 8) -> np.ndarray:
    h, w = arr.shape[:2]
    ph, pw = (-h) % m, (-w) % m
    if ph or pw:
        arr = np.pad(arr, ((0, ph), (0, pw), (0, 0)), mode="edge")
    return arr


def collect_split(model, root, split, names, device, need_flip=False, tag=""):
    X, Y0, Y0F, GT, P = [], [], [], [], []
    t0 = time.time()
    for i, fname in enumerate(names, 1):
        a, b = load_pair(root, split, fname)
        h, w = a.shape[:2]
        x = torch.from_numpy(pad_arr(a).transpose(2, 0, 1).copy()).unsqueeze(0).to(device)
        with torch.inference_mode():
            f, y0 = features_and_y0(model, x)
            y0 = y0[:, :, :h, :w].half().cpu()[0]
            if need_flip:
                yf = model(x.flip(-1)).clamp(0, 1).flip(-1)
                yf = yf[:, :, :h, :w].half().cpu()[0]
        gt = torch.from_numpy(b.transpose(2, 0, 1).copy()).half()
        X.append(f.cpu().numpy()[0].astype(np.float32))
        Y0.append(y0)
        if need_flip:
            Y0F.append(yf)
        GT.append(gt)
        P.append(float(psnr_per_image(y0.float().unsqueeze(0), gt.float().unsqueeze(0))[0]))
        if i % 100 == 0 or i == len(names):
            print(f"  [collect {split} {tag}] {i}/{len(names)} ({time.time()-t0:.0f}s)", flush=True)
    out = {"X": np.stack(X), "y0": Y0, "gt": GT, "p0": np.array(P, dtype=np.float64)}
    if need_flip:
        out["yf"] = Y0F
    return out


def build_cache(args, root, device, model):
    if args.cache.exists() and not args.rebuild_cache:
        print(f"[refit] loading cache {args.cache}", flush=True)
        return torch.load(args.cache, map_location="cpu", weights_only=False)
    tr_all = sorted(p.name for p in (root / "train" / "input").iterdir() if p.is_file())
    by = collections.defaultdict(list)
    for nm in tr_all:
        g = parse_name(nm)[0]
        if g in ("coral", "uieb", "euvp"):
            by[g].append(nm)
    rng = np.random.default_rng(42)
    euvp = list(by["euvp"])
    n_euvp = 8 if args.smoke and args.n_train_euvp == 1600 else args.n_train_euvp
    if len(euvp) > n_euvp:
        sel = sorted(rng.choice(len(euvp), n_euvp, replace=False))
        euvp = [euvp[j] for j in sel]
    tr_names = by["coral"] + by["uieb"] + euvp
    if args.limit_train:
        tr_names = tr_names[:args.limit_train]
    tr_groups = [parse_name(n)[0] for n in tr_names]

    te_names = [f for f in sorted(p.name for p in (root / "test" / "input").iterdir() if p.is_file())
                if parse_name(f)[0] in ("coral", "uieb", "euvp")]
    if args.limit_test:
        # keep group balance for smoke: take first N from each group
        cnt = collections.Counter(); sel = []
        for f in te_names:
            g = parse_name(f)[0]
            if cnt[g] < args.limit_test:
                sel.append(f); cnt[g] += 1
        te_names = sel
    te_groups = [parse_name(n)[0] for n in te_names]

    print(f"[refit] collecting cache: train={len(tr_names)} test={len(te_names)} "
          f"groups_train={dict(collections.Counter(tr_groups))}", flush=True)
    t0 = time.time()
    dtr = collect_split(model, root, "train", tr_names, device, need_flip=False, tag="train")
    dte = collect_split(model, root, "test", te_names, device, need_flip=True, tag="test")
    cached = {"tr_names": tr_names, "tr_groups": tr_groups,
              "tr_X": dtr["X"], "tr_y0": dtr["y0"], "tr_gt": dtr["gt"], "tr_p0": dtr["p0"],
              "te_names": te_names, "te_groups": te_groups,
              "te_X": dte["X"], "te_y0": dte["y0"], "te_yf": dte["yf"], "te_gt": dte["gt"],
              "te_p0": dte["p0"]}
    args.cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cached, args.cache)
    print(f"[refit] cache saved {args.cache} ({time.time()-t0:.0f}s)", flush=True)
    return cached


def train_style(Ztr, Y0, GT, P0, fit_idx, hold_idx, device, *,
                seed, rng_seed, epochs=40, hid=256, lr=1e-3, batch=32, crop=256,
                sample_w=None, select_pos=None, warm_state=None,
                loss_kind="l1", grad_w=0.1, name=""):
    torch.manual_seed(seed)
    head = GatedStyleHead(Ztr.shape[1], hid=hid, use_gate=False).to(device)
    if warm_state is not None:
        head.load_state_dict(warm_state)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-3)
    rng = np.random.default_rng(rng_seed)
    idx_pos = {int(g): p for p, g in enumerate(fit_idx)}
    base_hold = P0[hold_idx].astype(np.float64).copy() if select_pos is not None else None
    best = (-1e9, None, -1)
    t0 = time.time()
    for ep in range(epochs):
        head.train()
        perm = rng.permutation(fit_idx)
        for s in range(0, len(perm), batch):
            gi = perm[s:s + batch]
            yb, gb = batch_crops(Y0, GT, gi, crop, rng, device)
            raw, g = head(Ztr[gi].to(device))
            out = apply_style(yb, raw, g)
            if loss_kind == "mse":
                loss = F.mse_loss(out, gb)
                if grad_w > 0:
                    loss = loss + grad_w * gradient_loss(out, gb)
            elif sample_w is not None:
                wb = torch.from_numpy(sample_w[[idx_pos[i] for i in gi]]).to(device)
                l1 = F.l1_loss(out, gb, reduction="none").mean(dim=(1, 2, 3))
                loss = (wb * l1).mean() + grad_w * wb.mean() * gradient_loss(out, gb)
            else:
                loss = F.l1_loss(out, gb) + grad_w * gradient_loss(out, gb)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
        if ep % 2 == 1 or ep == epochs - 1:
            if select_pos is not None:
                hp = base_hold.copy()
                head.eval()
                with torch.inference_mode():
                    for kp in select_pos:
                        j = int(hold_idx[kp])
                        raw, _ = head(Ztr[j:j + 1].to(device))
                        out = apply_style(Y0[j].float().unsqueeze(0).to(device), raw, None)
                        hp[kp] = float(psnr_per_image(out, GT[j].float().unsqueeze(0).to(device))[0])
                hm = float(hp.mean())
            else:
                hp, _ = psnr_on_full(head, Ztr, Y0, GT, hold_idx, device)
                hm = float(hp.mean())
            if hm > best[0]:
                best = (hm, {k: v.detach().clone() for k, v in head.state_dict().items()}, ep)
    if best[1] is not None:
        head.load_state_dict(best[1])
    head.eval()
    print(f"  [head {name}] holdout {best[0]:.4f} @ep{best[2]+1} ({time.time()-t0:.0f}s)", flush=True)
    return head, float(best[0]), int(best[2] + 1)


def train_gate(Ztr, tr_groups, fit_idx, hold_idx, Zte, te_groups, device, *,
               K=5, epochs=60, seed=42, d_in=678):
    gmap = {"coral": 0, "uieb": 1, "euvp": 2}
    ytr_dom = np.array([gmap[g] for g in tr_groups])
    yte_dom = np.array([gmap[g] for g in te_groups])
    cnt = np.array([max(1, (ytr_dom[fit_idx] == k).sum()) for k in range(3)], dtype=np.float32)
    w_cls = torch.tensor(cnt.sum() / (3.0 * cnt), device=device)
    sum_h = np.zeros((len(hold_idx), 3), dtype=np.float64)
    sum_t = np.zeros((len(te_groups), 3), dtype=np.float64)
    clfs, infos = [], []
    for kk in range(K):
        torch.manual_seed(seed + 1000 + 97 * kk)
        clf = DomainClf(d_in).to(device)
        opt = torch.optim.AdamW(clf.parameters(), lr=1e-3, weight_decay=1e-2)
        best = (-1e9, None, -1)
        for ep in range(epochs):
            clf.train()
            perm = torch.randperm(len(fit_idx))
            for s in range(0, len(perm), 64):
                gi = fit_idx[perm[s:s + 64].numpy()]
                loss = F.cross_entropy(clf(Ztr[gi].to(device)),
                                        torch.tensor(ytr_dom[gi], dtype=torch.long, device=device),
                                        weight=w_cls)
                opt.zero_grad(); loss.backward(); opt.step()
            if ep % 4 == 3 or ep == epochs - 1:
                clf.eval()
                with torch.no_grad():
                    lh = clf(Ztr[hold_idx].to(device))
                    ah = lh.argmax(1).cpu().numpy(); yh = ytr_dom[hold_idx]
                    bal = float(np.mean([(ah[yh == k] == k).mean()
                                         for k in range(3) if (yh == k).any()]))
                if bal > best[0]:
                    best = (bal, {k2: v.detach().clone() for k2, v in clf.state_dict().items()}, ep)
        if best[1] is not None:
            clf.load_state_dict(best[1])
        clf.eval()
        with torch.no_grad():
            ph = F.softmax(clf(Ztr[hold_idx].to(device)), 1).cpu().numpy()
            pt = F.softmax(clf(Zte.to(device)), 1).cpu().numpy()
        sum_h += ph; sum_t += pt
        ta = float((pt.argmax(1) == yte_dom).mean())
        clfs.append({k2: v.detach().cpu() for k2, v in clf.state_dict().items()})
        infos.append({"k": kk, "hold_bal": float(best[0]), "test_acc": ta})
        print(f"  [gate {kk}] hold_bal={best[0]:.3f} test_acc={ta:.3f}", flush=True)
    ph_m, pt_m = sum_h / K, sum_t / K
    pdom_h = ph_m[:, :2].sum(1).astype(np.float32)
    pdom_t = pt_m[:, :2].sum(1).astype(np.float32)
    ens_acc = float((pt_m.argmax(1) == yte_dom).mean())
    return clfs, pdom_h, pdom_t, ens_acc, infos


def compute_oof(Ztr, Y0, GT, P0, tr_groups, hold_mask, fit_idx, hold_idx, device, *,
                seed=42, folds=4, epochs=22, crop=256):
    rng_f = np.random.default_rng(seed + 7)
    fold_id = np.full(len(tr_groups), -1, dtype=int)
    fit_groups = tr_groups[fit_idx]
    for gname in ("coral", "uieb", "euvp"):
        ids = fit_idx[fit_groups == gname].copy()
        rng_f.shuffle(ids)
        for j, i in enumerate(ids):
            fold_id[i] = j % folds
    oof = np.full(len(tr_groups), np.nan, dtype=np.float64)
    t0 = time.time()
    for k in range(folds):
        val_idx = np.where((fold_id == k) & (~hold_mask))[0]
        tr_idx = np.where((fold_id != k) & (~hold_mask))[0]
        if len(val_idx) == 0 or len(tr_idx) == 0:
            continue
        h, _, _ = train_style(Ztr, Y0, GT, P0, tr_idx, hold_idx, device,
                              seed=seed + 31 * k, rng_seed=seed + 31 * k,
                              epochs=epochs, hid=256, lr=1e-3, batch=32, crop=crop,
                              name=f"oof{k}")
        ps, _ = psnr_on_full(h, Ztr, Y0, GT, val_idx, device)
        oof[val_idx] = ps - P0[val_idx]
        print(f"  [oof fold {k}] n_val={len(val_idx)} mean_delta={float((ps-P0[val_idx]).mean()):+.3f} "
              f"frac_pos={float(((ps-P0[val_idx])>0.02).mean()):.2f} ({time.time()-t0:.0f}s)", flush=True)
    return oof


def eval_test(te_names, te_groups, te_y0, te_yf, te_gt, te_p0, Zte, device,
              heads, pdom_t, tau=0.8):
    members = ["neg", "mlp123", "wide", "pca", "mse"]
    raws = {m: raw_matrix(heads[m], Zte, device) for m in members}
    ens = np.mean([raws[m] for m in members], 0).astype(np.float32)
    N = len(te_names)
    arr = {k: np.zeros(N, dtype=np.float64) for k in
           ("base_psnr", "tta_psnr", "style_psnr", "final_psnr")}
    arr.update({k: np.zeros(N, dtype=np.float64) for k in
                ("base_ssim", "tta_ssim", "final_ssim")})
    t0 = time.time()
    with torch.inference_mode():
        for i in range(N):
            y0 = te_y0[i].float().to(device)
            yf = te_yf[i].float().to(device)
            gt = te_gt[i].float().to(device)
            yt = (0.5 * (y0 + yf)).clamp(0, 1)
            raw = torch.from_numpy(ens[i:i + 1]).to(device)
            styled = apply_style(yt.unsqueeze(0), raw, None)[0]
            g = torch.tensor([1.0 if pdom_t[i] >= tau else 0.0], device=device)
            final = apply_style(yt.unsqueeze(0), raw, g)[0]
            for k, pred in (("base", y0), ("tta", yt), ("style", styled), ("final", final)):
                p = pred.unsqueeze(0).clamp(0, 1)
                arr[f"{k}_psnr"][i] = float(psnr_per_image(p, gt.unsqueeze(0))[0])
            arr["base_ssim"][i] = calculate_ssim(y0.unsqueeze(0), gt.unsqueeze(0))
            arr["tta_ssim"][i] = calculate_ssim(yt.unsqueeze(0), gt.unsqueeze(0))
            arr["final_ssim"][i] = calculate_ssim(final.unsqueeze(0), gt.unsqueeze(0))
            if (i + 1) % 100 == 0 or i + 1 == N:
                el = time.time() - t0
                print(f"  [eval] {i+1}/{N} {el:.0f}s eta {el/(i+1)*(N-i-1):.0f}s", flush=True)
    return arr, ens


def boot_ci(d, nboot=20000, seed=42):
    rng = np.random.default_rng(seed)
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(nboot)])
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--npz", type=Path, default=None)
    ap.add_argument("--save-heads", type=Path, default=None)
    ap.add_argument("--tag", default="v2")
    ap.add_argument("--n-train-euvp", type=int, default=1600)
    ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--limit-test", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--mse-epochs", type=int, default=8)
    ap.add_argument("--mse-lr", type=float, default=2e-4)
    ap.add_argument("--mse-batch", type=int, default=8)
    ap.add_argument("--oof-folds", type=int, default=4)
    ap.add_argument("--oof-epochs", type=int, default=22)
    ap.add_argument("--gate-k", type=int, default=5)
    ap.add_argument("--gate-epochs", type=int, default=60)
    ap.add_argument("--tau", type=float, default=0.8)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--rebuild-cache", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--skip-train", action="store_true", help="eval using --load-heads")
    ap.add_argument("--load-heads", type=Path, default=None)
    args = ap.parse_args()

    if args.smoke:
        if args.epochs == 40:
            args.epochs = 2
        if args.oof_folds == 4:
            args.oof_folds = 2
        if args.oof_epochs == 22:
            args.oof_epochs = 1
        if args.gate_epochs == 60:
            args.gate_epochs = 2
        if args.gate_k == 5:
            args.gate_k = 1
        if args.mse_epochs == 8:
            args.mse_epochs = 1

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    root = args.data
    t_start = time.time()

    import xbench
    model = None
    cached = None
    if args.cache.exists() and not args.rebuild_cache:
        print(f"[refit] loading cache {args.cache}", flush=True)
        cached = torch.load(args.cache, map_location="cpu", weights_only=False)
    else:
        model, _, _, _, _ = xbench.load_model(args.ckpt, device)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        cached = build_cache(args, root, device, model)
    if model is not None:
        del model
        torch.cuda.empty_cache()

    tr_names = list(cached["tr_names"]); tr_groups = np.array(cached["tr_groups"])
    te_names = list(cached["te_names"]); te_groups = np.array(cached["te_groups"])
    tr_X = cached["tr_X"].astype(np.float32); te_X = cached["te_X"].astype(np.float32)
    tr_y0, tr_gt, tr_p0 = cached["tr_y0"], cached["tr_gt"], cached["tr_p0"].astype(np.float64)
    te_y0, te_yf, te_gt, te_p0 = (cached["te_y0"], cached["te_yf"], cached["te_gt"],
                                  cached["te_p0"].astype(np.float64))
    xm = tr_X.mean(0); xs = tr_X.std(0) + 1e-8
    Ztr = torch.from_numpy(((tr_X - xm) / xs).astype(np.float32))
    Zte = torch.from_numpy(((te_X - xm) / xs).astype(np.float32))
    d_in = int(tr_X.shape[1])
    print(f"[refit] {args.tag}: train={len(tr_names)} test={len(te_names)} d_in={d_in} "
          f"test base PSNR {te_p0.mean():.3f} "
          f"(coral {te_p0[te_groups=='coral'].mean():.3f}, "
          f"uieb {te_p0[te_groups=='uieb'].mean():.3f}, "
          f"euvp {te_p0[te_groups=='euvp'].mean():.3f})", flush=True)

    # holdout split identical to D3/D4/D5/D6
    rng2 = np.random.default_rng(0)
    hold = np.zeros(len(tr_names), dtype=bool)
    for gname in ("coral", "uieb", "euvp"):
        ids = np.where(tr_groups == gname)[0]
        if len(ids) == 0:
            continue
        rng2.shuffle(ids)
        hold[ids[:max(1, int(0.1 * len(ids)))]] = True
    fit_idx = np.where(~hold)[0]; hold_idx = np.where(hold)[0]
    print(f"[refit] fit={len(fit_idx)} hold={len(hold_idx)}", flush=True)

    heads = {}
    info = {"tag": args.tag, "ckpt": str(args.ckpt), "train": len(tr_names),
            "test": len(te_names), "tau": args.tau, "heads_holdout": {}}

    if args.skip_train:
        hc = torch.load(args.load_heads, map_location="cpu", weights_only=False)
        xm = np.asarray(hc["xm"], dtype=np.float32); xs = np.asarray(hc["xs"], dtype=np.float32)
        Ztr = torch.from_numpy(((tr_X - xm) / xs).astype(np.float32))
        Zte = torch.from_numpy(((te_X - xm) / xs).astype(np.float32))
        for m in ("mlp42", "mlp123", "wide", "mse", "neg"):
            h = GatedStyleHead(d_in, hid=(512 if m == "wide" else 256), use_gate=False).to(device)
            h.load_state_dict(hc["heads"][m]); h.eval(); heads[m] = h
        from probe_style_extra import LowRankStyleHead as LRH
        hp = LRH(d_in, hc["basis"].float(), hid=256).to(device)
        hp.load_state_dict(hc["heads"]["pca"]); hp.eval(); heads["pca"] = hp
        # gate ensemble
        sum_h = np.zeros((len(hold_idx), 3)); sum_t = np.zeros((len(te_names), 3))
        for sd in hc["gate"]["clfs"]:
            clf = DomainClf(d_in).to(device); clf.load_state_dict(sd); clf.eval()
            with torch.no_grad():
                sum_h += F.softmax(clf(Ztr[hold_idx].to(device)), 1).cpu().numpy()
                sum_t += F.softmax(clf(Zte.to(device)), 1).cpu().numpy()
        K = len(hc["gate"]["clfs"])
        pdom_h = (sum_h / K)[:, :2].sum(1).astype(np.float32)
        pdom_t = (sum_t / K)[:, :2].sum(1).astype(np.float32)
    else:
        # ---------------- base heads (D3/D4/D5) ----------------
        mlp42, v42, e42 = train_style(Ztr, tr_y0, tr_gt, tr_p0, fit_idx, hold_idx, device,
                                      seed=42, rng_seed=42, epochs=args.epochs, hid=256,
                                      lr=1e-3, batch=32, crop=args.crop, name="mlp42")
        heads["mlp42"] = mlp42
        info["heads_holdout"]["mlp42"] = [v42, e42]
        mlp123, v123, e123 = train_style(Ztr, tr_y0, tr_gt, tr_p0, fit_idx, hold_idx, device,
                                         seed=123, rng_seed=123, epochs=args.epochs, hid=256,
                                         lr=1e-3, batch=32, crop=args.crop, name="mlp123")
        heads["mlp123"] = mlp123
        info["heads_holdout"]["mlp123"] = [v123, e123]
        wide, vw, ew = train_style(Ztr, tr_y0, tr_gt, tr_p0, fit_idx, hold_idx, device,
                                   seed=42 + 500, rng_seed=42 + 501, epochs=args.epochs, hid=512,
                                   lr=1e-3, batch=32, crop=args.crop, name="wide")
        heads["wide"] = wide
        info["heads_holdout"]["wide"] = [vw, ew]

        # pca basis from oracle affine residuals of fit images
        eye = torch.eye(3, device=device)
        raws = []
        with torch.inference_mode():
            for j in fit_idx:
                y0 = tr_y0[j].float().to(device); gt = tr_gt[j].float().to(device)
                hh, ww = y0.shape[-2:]; ss = min(256, hh, ww)
                tp, lf = (hh - ss) // 2, (ww - ss) // 2
                Y = y0[:, tp:tp + ss, lf:lf + ss].reshape(3, -1)
                G = gt[:, tp:tp + ss, lf:lf + ss].reshape(3, -1)
                A = torch.cat([Y.t(), torch.ones(Y.shape[1], 1, device=device)], 1)
                T = torch.linalg.solve(A.t() @ A + 1e-4 * torch.eye(4, device=device), A.t() @ G.t())
                M = T[:3, :].t()
                rawM = torch.atanh(((M - eye) / 0.8).clamp(-0.999, 0.999))
                rawb = torch.atanh((T[3, :] / 0.3).clamp(-0.999, 0.999))
                raws.append(torch.cat([rawM.flatten(), rawb]).cpu())
        R = torch.stack(raws).float()
        R = R - R.mean(0, keepdim=True)
        _, S, Vt = torch.linalg.svd(R, full_matrices=False)
        k_pca = min(8, Vt.shape[0])
        V = Vt[:k_pca].t().contiguous()
        info["pca_explained"] = float((S[:k_pca] ** 2).sum() / (S ** 2).sum())
        torch.manual_seed(42 + 600)
        hpca = LowRankStyleHead(d_in, V, hid=256).to(device)
        optp = torch.optim.AdamW(hpca.parameters(), lr=1e-3, weight_decay=1e-3)
        rngt = np.random.default_rng(42 + 601)
        best = (-1e9, None, -1); tp0 = time.time()
        for ep in range(args.epochs):
            hpca.train()
            perm = rngt.permutation(fit_idx)
            for s in range(0, len(perm), 32):
                gi = perm[s:s + 32]
                yb, gb = batch_crops(tr_y0, tr_gt, gi, args.crop, rngt, device)
                raw, g = hpca(Ztr[gi].to(device))
                out = apply_style(yb, raw, g)
                loss = F.l1_loss(out, gb) + 0.1 * gradient_loss(out, gb)
                optp.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(hpca.parameters(), 1.0); optp.step()
            if ep % 2 == 1 or ep == args.epochs - 1:
                hp, _ = psnr_on_full(hpca, Ztr, tr_y0, tr_gt, hold_idx, device)
                if float(hp.mean()) > best[0]:
                    best = (float(hp.mean()), {k: v.detach().clone() for k, v in hpca.state_dict().items()}, ep)
        if best[1] is not None:
            hpca.load_state_dict(best[1])
        hpca.eval()
        heads["pca"] = hpca
        info["heads_holdout"]["pca"] = [best[0], int(best[2] + 1)]
        print(f"  [head pca] holdout {best[0]:.4f} @ep{best[2]+1} ({time.time()-tp0:.0f}s)", flush=True)

        # mse: warm-start from mlp42, MSE finetune
        mse, vm, em = train_style(Ztr, tr_y0, tr_gt, tr_p0, fit_idx, hold_idx, device,
                                  seed=42, rng_seed=42 + 777, epochs=args.mse_epochs, hid=256,
                                  lr=args.mse_lr, batch=args.mse_batch, crop=args.crop,
                                  warm_state=mlp42.state_dict(), loss_kind="mse", grad_w=0.0,
                                  name="mse")
        heads["mse"] = mse
        info["heads_holdout"]["mse"] = [vm, em]

        # ---------------- gate ensemble ----------------
        clfs, pdom_h, pdom_t, ens_acc, clf_infos = train_gate(
            Ztr, tr_groups, fit_idx, hold_idx, Zte, te_groups, device,
            K=args.gate_k, epochs=args.gate_epochs, seed=args.seed, d_in=d_in)
        info["gate"] = {"ens_test_acc": ens_acc, "members": clf_infos,
                        "pdom_by_group": {g: float(pdom_t[te_groups == g].mean())
                                          for g in ("coral", "uieb", "euvp")}}

        # ---------------- OOF + neg head (P9) ----------------
        oof = compute_oof(Ztr, tr_y0, tr_gt, tr_p0, tr_groups, hold, fit_idx, hold_idx,
                          device, seed=args.seed, folds=args.oof_folds,
                          epochs=args.oof_epochs, crop=args.crop)
        oof_f = oof[fit_idx]
        w_neg = np.where(oof_f > 0.02, 1.0, 0.25).astype(np.float32)
        print(f"[refit] OOF delta frac_pos={float((oof_f>0.02).mean()):.3f} "
              f"w_neg mean={w_neg.mean():.3f}", flush=True)
        # guard: if OOF not computed (smoke folds empty), fall back to ones
        if np.isnan(oof_f).any():
            oof_f = np.nan_to_num(oof_f, nan=0.0)
            w_neg = np.where(oof_f > 0.02, 1.0, 0.25).astype(np.float32)
        open_h = np.where(pdom_h >= args.tau)[0]
        neg, vn, en = train_style(Ztr, tr_y0, tr_gt, tr_p0, fit_idx, hold_idx, device,
                                  seed=args.seed + 900, rng_seed=args.seed + 901,
                                  epochs=args.epochs, hid=256, lr=1e-3, batch=32,
                                  crop=args.crop, sample_w=w_neg, select_pos=open_h,
                                  name="neg")
        heads["neg"] = neg
        info["heads_holdout"]["neg"] = [vn, en]
        info["open_holdout"] = int(len(open_h))

        if args.save_heads:
            args.save_heads.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"xm": xm, "xs": xs, "d_in": d_in, "tag": args.tag,
                        "heads": {m: {k: v.detach().cpu() for k, v in h.state_dict().items()}
                                  for m, h in heads.items()},
                        "basis": V.cpu(),
                        "gate": {"clfs": clfs, "K": args.gate_k, "epochs": args.gate_epochs,
                                 "seed": args.seed},
                        "meta": info}, args.save_heads)
            print(f"[refit] saved heads {args.save_heads}", flush=True)

    info["eval_seconds"] = None
    t_ev = time.time()
    arr, ens = eval_test(te_names, te_groups, te_y0, te_yf, te_gt, te_p0, Zte, device,
                         heads, pdom_t, tau=args.tau)
    info["eval_seconds"] = round(time.time() - t_ev, 1)

    base = arr["base_psnr"]
    out = {"tag": args.tag, "ckpt": str(args.ckpt), "n": len(te_names), "tau": args.tau,
           "seconds": round(time.time() - t_start, 1),
           "config": {"epochs": args.epochs, "mse_epochs": args.mse_epochs,
                      "oof_folds": args.oof_folds, "oof_epochs": args.oof_epochs,
                      "gate_k": args.gate_k, "gate_epochs": args.gate_epochs,
                      "seed": args.seed, "n_train_euvp": args.n_train_euvp},
           "train": len(tr_names), "test": len(te_names),
           "info": info, "variants": {}}
    for k in ("base", "tta", "style", "final"):
        ps = arr[f"{k}_psnr"]
        d = ps - base
        lo, hi = boot_ci(d)
        grp = {g: float(ps[te_groups == g].mean()) for g in ("coral", "uieb", "euvp")}
        gd = {g: float(d[te_groups == g].mean()) for g in ("coral", "uieb", "euvp")}
        out["variants"][k] = {"pooled": float(ps.mean()), "delta_vs_base": float(d.mean()),
                              "ci95": [lo, hi], "groups": grp, "group_delta_vs_base": gd,
                              "win": float((d > 0).mean())}
        print(f"[refit] {args.tag} {k:5s} pooled {ps.mean():.4f} d={d.mean():+.4f} "
              f"CI[{lo:+.4f},{hi:+.4f}] win={float((d>0).mean()):.3f} "
              f"groups={ {g: round(grp[g], 3) for g in grp} } "
              f"d_groups={ {g: round(gd[g], 3) for g in gd} }", flush=True)
    for k in ("base", "tta", "final"):
        out["variants"][k]["ssim"] = float(arr[f"{k}_ssim"].mean())
    out["variants"]["final"]["ssim_groups"] = {
        g: float(arr["final_ssim"][te_groups == g].mean()) for g in ("coral", "uieb", "euvp")}
    out["macro"] = {k: float(np.mean([out["variants"][k]["groups"][g]
                                      for g in ("coral", "uieb", "euvp")]))
                    for k in ("base", "tta", "style", "final")}
    print(f"[refit] macro PSNR: " + ", ".join(f"{k}={out['macro'][k]:.4f}"
                                              for k in ("base", "tta", "style", "final")), flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[refit] saved {args.out}", flush=True)
    if args.npz:
        np.savez_compressed(
            args.npz, names=np.array(te_names), groups=te_groups,
            pdom=pdom_t, hold_pdom=pdom_h, hold_groups=tr_groups[hold_idx],
            hold_base=tr_p0[hold_idx],
            **arr,
            ens_raw=ens.astype(np.float32),
            hold_oof_delta=oof if not args.skip_train else np.zeros(len(tr_names), dtype=np.float32))
        print(f"[refit] saved {args.npz}", flush=True)


if __name__ == "__main__":
    main()
