"""D3-full v2: full-image style head + domain-reliability gate (cached data).

Diagnosis from D3-full v1 (NORES):
  * full-trained un-gated style MLP: coral +1.70, UIEB +0.88, EUVP -0.19
  * learned continuous gate:         coral +1.77, UIEB +1.26, EUVP -0.24
  * the learned gate does not shut on EUVP; closing the residual on all EUVP
    images would already give pooled +0.18 (coral/UIEB gains intact).
So the missing piece is a *reliability / domain* gate that closes on images
whose target style is not captured by the head (EUVP), while keeping the
large coral/UIEB target-style gains.

This script:
  1. builds (or reuses, --cache) a full-image feature + y0/gt cache for the
     probe-train subset and the test split (one forward pass per image);
  2. trains the residual-affine style heads (mlp, gate) on the cache;
  3. trains a 3-class source-domain classifier on the frozen features
     (coral / UIEB / EUVP) and uses p(non-EUVP) as a reliability gate;
  4. evaluates on the full-image test protocol: base, style heads, style head
     x soft/hard domain gate, and oracle-domain / oracle-image upper bounds.

The domain classifier uses only the training source tags and frozen input
features; at test time it never sees any label.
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

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parents[1] / "data" / "video131", HERE.parents[1] / "scripts"):
    if str(_p) not in sys.path and Path(_p).exists():
        sys.path.insert(0, str(_p))

from probe_affine_ceiling import psnr_per_image  # noqa: E402
from probe_gated_style import (  # noqa: E402
    GatedStyleHead, apply_style, features_and_y0, stratified_boot,
)
from probe_gated_style_full import (  # noqa: E402
    batch_crops, psnr_on_full, summarize,
)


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


def collect_split(model, root, split, names, device, tag=""):
    X, Y0, GT, P = [], [], [], []
    t0 = time.time()
    for i, fname in enumerate(names, 1):
        a, b = load_pair(root, split, fname)
        h, w = a.shape[:2]
        x = torch.from_numpy(pad_arr(a).transpose(2, 0, 1).copy()).unsqueeze(0).to(device)
        with torch.inference_mode():
            f, y0 = features_and_y0(model, x)
        y0 = y0[:, :, :h, :w].half().cpu()[0]
        gt = torch.from_numpy(b.transpose(2, 0, 1).copy()).half()
        X.append(f.cpu().numpy()[0].astype(np.float32))
        Y0.append(y0); GT.append(gt)
        P.append(float(psnr_per_image(y0.float().unsqueeze(0), gt.float().unsqueeze(0))[0]))
        if i % 100 == 0 or i == len(names):
            print(f"  [collect {split} {tag}] {i}/{len(names)} ({time.time()-t0:.0f}s)", flush=True)
    return {"X": np.stack(X), "y0": Y0, "gt": GT, "p0": np.array(P, dtype=np.float64)}


class DomainClf(nn.Module):
    def __init__(self, d_in, hid=256, n_cls=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hid), nn.SiLU(inplace=True), nn.Dropout(0.2),
            nn.Linear(hid, hid // 2), nn.SiLU(inplace=True), nn.Dropout(0.2),
            nn.Linear(hid // 2, n_cls))

    def forward(self, x):
        return self.net(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--npz", type=Path, default=None)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--reuse-cache", action="store_true")
    ap.add_argument("--tag", default="nores")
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
    ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--test-per-group", type=int, default=0)
    ap.add_argument("--save-heads", type=Path, default=None)
    ap.add_argument("--skip-style", action="store_true",
                    help="only domain classifier + evaluation (requires --load-heads)")
    ap.add_argument("--load-heads", type=Path, default=None)
    args = ap.parse_args()

    import xbench
    from xbench import parse_name
    from train_rgb_v7 import gradient_loss

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    root = args.data

    # ---------------- cache ----------------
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

    model = None
    cached = None
    if args.reuse_cache and args.cache.exists():
        print(f"[d3v2] loading cache {args.cache}", flush=True)
        cached = torch.load(args.cache, map_location="cpu", weights_only=False)
        tr_names = list(cached["tr_names"]); tr_groups = np.array(cached["tr_groups"])
        te_names = list(cached["te_names"]); te_groups = np.array(cached["te_groups"])
    if cached is None:
        model, _, _, _, _ = xbench.load_model(args.ckpt, device)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        print(f"[d3v2] collecting full cache {args.tag}: train={len(tr_names)} test={len(te_names)}", flush=True)
        dtr = collect_split(model, root, "train", tr_names, device, "train")
        dte = collect_split(model, root, "test", te_names, device, "test")
        cached = {"tr_names": tr_names, "tr_groups": tr_groups.tolist(),
                  "tr_X": dtr["X"], "tr_y0": dtr["y0"], "tr_gt": dtr["gt"], "tr_p0": dtr["p0"],
                  "te_names": te_names, "te_groups": te_groups.tolist(),
                  "te_X": dte["X"], "te_y0": dte["y0"], "te_gt": dte["gt"], "te_p0": dte["p0"]}
        args.cache.parent.mkdir(parents=True, exist_ok=True)
        print(f"[d3v2] saving cache {args.cache}", flush=True)
        t0 = time.time()
        torch.save(cached, args.cache)
        print(f"[d3v2] cache saved ({time.time()-t0:.0f}s)", flush=True)
    if model is None:
        # needed only for nothing here (all feats/y0 cached), skip loading backbone
        pass

    tr_X = cached["tr_X"].astype(np.float32); tr_y0 = cached["tr_y0"]; tr_gt = cached["tr_gt"]
    tr_p0 = cached["tr_p0"].astype(np.float64)
    te_X = cached["te_X"].astype(np.float32); te_y0 = cached["te_y0"]; te_gt = cached["te_gt"]
    te_p0 = cached["te_p0"].astype(np.float64)
    xm, xs = tr_X.mean(0), tr_X.std(0) + 1e-8
    Ztr = torch.from_numpy(((tr_X - xm) / xs).astype(np.float32))
    Zte = torch.from_numpy(((te_X - xm) / xs).astype(np.float32))
    print(f"[d3v2] {args.tag} train={len(tr_names)} test={len(te_names)} "
          f"baseline full PSNR {te_p0.mean():.3f} "
          f"(coral {te_p0[te_groups=='coral'].mean():.3f}, "
          f"uieb {te_p0[te_groups=='uieb'].mean():.3f}, "
          f"euvp {te_p0[te_groups=='euvp'].mean():.3f})", flush=True)

    rng2 = np.random.default_rng(0)
    hold = np.zeros(len(tr_names), dtype=bool)
    for gname in ("coral", "uieb", "euvp"):
        ids = np.where(tr_groups == gname)[0]
        if len(ids) == 0:
            continue
        rng2.shuffle(ids)
        hold[ids[:max(1, int(args.holdout_frac * len(ids)))]] = True
    fit_idx = np.where(~hold)[0]; hold_idx = np.where(hold)[0]

    def train_style(mode: str, train_idx, select_idx, epochs, seed_off=0):
        use_gate = (mode == "gate")
        head = GatedStyleHead(Ztr.shape[1], use_gate=use_gate).to(device)
        opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-3)
        rngt = np.random.default_rng(args.seed + seed_off + (100 if use_gate else 0))
        best = (-1e9, None, -1, None)
        t0 = time.time()
        for ep in range(epochs):
            if use_gate:
                head.force_open = ep < args.warmup
            head.train()
            perm = rngt.permutation(train_idx)
            for s in range(0, len(perm), args.train_batch):
                gi = perm[s:s + args.train_batch]
                yb, gb = batch_crops(tr_y0, tr_gt, gi, args.crop, rngt, device)
                raw, g = head(Ztr[gi].to(device))
                out = apply_style(yb, raw, g)
                loss = F.l1_loss(out, gb) + 0.1 * gradient_loss(out, gb)
                if use_gate and not head.force_open:
                    loss = loss + args.gate_reg * g.mean()
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                opt.step()
            if ep % 2 == 1 or ep == epochs - 1:
                hps, _ = psnr_on_full(head, Ztr, tr_y0, tr_gt, select_idx, device)
                hm = float(hps.mean())
                if hm > best[0]:
                    best = (hm, {k: v.detach().clone() for k, v in head.state_dict().items()}, ep, None)
        if best[1] is not None:
            head.load_state_dict(best[1])
        print(f"  [style {mode}] best holdout full {best[0]:.3f} @ep{best[2]+1} ({time.time()-t0:.0f}s)", flush=True)
        return head, float(best[0]), int(best[2])

    # ---------------- style heads ----------------
    heads = {}
    if args.load_heads is not None:
        hc = torch.load(args.load_heads, map_location="cpu", weights_only=False)
        xm = np.asarray(hc["xm"], dtype=np.float32); xs = np.asarray(hc["xs"], dtype=np.float32)
        Ztr = torch.from_numpy(((tr_X - xm) / xs).astype(np.float32))
        Zte = torch.from_numpy(((te_X - xm) / xs).astype(np.float32))
        for m, sd in hc["methods"].items():
            h = GatedStyleHead(Ztr.shape[1], use_gate=(m == "gate")).to(device)
            h.load_state_dict(sd); h.force_open = False
            heads[m] = h
        print(f"[d3v2] loaded style heads {list(heads.keys())}", flush=True)
    elif not args.skip_style:
        for mode in ("mlp", "gate"):
            torch.manual_seed(args.seed)
            h, hp, ep = train_style(mode, fit_idx, hold_idx, args.epochs)
            heads[mode] = h
        if args.save_heads is not None:
            torch.save({"methods": {m: {k: v.detach().cpu() for k, v in h.state_dict().items()}
                                    for m, h in heads.items()},
                        "xm": xm, "xs": xs, "d_in": int(Ztr.shape[1]), "hid": 256},
                       args.save_heads)
            print(f"[d3v2] saved heads {args.save_heads}", flush=True)

    # ---------------- domain classifier ----------------
    gmap = {"coral": 0, "uieb": 1, "euvp": 2}
    ytr_dom = np.array([gmap[g] for g in tr_groups])
    yte_dom = np.array([gmap[g] for g in te_groups])
    clf = DomainClf(Ztr.shape[1]).to(device)
    cnt = np.array([max(1, (ytr_dom[fit_idx] == k).sum()) for k in range(3)], dtype=np.float32)
    w_cls = torch.tensor(cnt.sum() / (3.0 * cnt), device=device)
    opt_c = torch.optim.AdamW(clf.parameters(), lr=args.lr, weight_decay=1e-2)
    best_c = (-1e9, None, -1)
    yzf = torch.tensor(ytr_dom[fit_idx], dtype=torch.long)
    for ep in range(60):
        clf.train()
        perm = torch.randperm(len(fit_idx))
        for s in range(0, len(perm), 64):
            gi = fit_idx[perm[s:s + 64].numpy()]
            xb = Ztr[gi].to(device)
            yb = torch.tensor(ytr_dom[gi], dtype=torch.long, device=device)
            logits = clf(xb)
            loss = F.cross_entropy(logits, yb, weight=w_cls)
            opt_c.zero_grad(); loss.backward(); opt_c.step()
        if ep % 4 == 3 or ep == 59:
            clf.eval()
            with torch.no_grad():
                lh = clf(Ztr[hold_idx].to(device))
                acc = float((lh.argmax(1).cpu().numpy() == ytr_dom[hold_idx]).mean())
                bal = float(np.mean([(lh.argmax(1).cpu().numpy()[ytr_dom[hold_idx] == k] == k).mean()
                                     for k in range(3) if (ytr_dom[hold_idx] == k).any()]))
                ce = float(F.cross_entropy(lh, torch.tensor(ytr_dom[hold_idx], device=device)).item())
            if bal > best_c[0]:
                best_c = (bal, {k: v.detach().clone() for k, v in clf.state_dict().items()}, ep)
    if best_c[1] is not None:
        clf.load_state_dict(best_c[1])
    clf.eval()
    with torch.no_grad():
        ph_sub = F.softmax(clf(Ztr[hold_idx].to(device)), 1).cpu().numpy()
        pt = F.softmax(clf(Zte.to(device)), 1).cpu().numpy()
    ph_full = np.zeros((len(tr_names), 3), dtype=np.float32)
    ph_full[hold_idx] = ph_sub
    print(f"[d3v2] domain clf holdout bal_acc={best_c[0]:.3f} @ep{best_c[2]+1}; "
          f"test argmax acc={float((pt.argmax(1)==yte_dom).mean()):.3f}", flush=True)

    # ---------------- evaluate gates on full test ----------------
    def eval_variant(name, head, gate_fn, split="test"):
        if split == "test":
            Z, Y0, GT, P0, grp, prob = Zte, te_y0, te_gt, te_p0, te_groups, pt
            idxs = np.arange(len(te_names))
        else:
            Z, Y0, GT, P0, grp, prob = Ztr, tr_y0, tr_gt, tr_p0, tr_groups, ph_full
            idxs = hold_idx
        head.eval()
        t0 = time.time()
        ps, gs = [], []
        with torch.no_grad():
            for j in idxs:
                raw, g_head = head(Z[j:j + 1].to(device))
                gv = gate_fn(g_head, prob[j], grp[j], j)
                out = apply_style(Y0[j].float().unsqueeze(0).to(device), raw, gv)
                ps.append(float(psnr_per_image(out, GT[j].float().unsqueeze(0).to(device))[0]))
                gs.append(float(gv.item()))
        ps = np.array(ps); gs = np.array(gs)
        res = summarize(P0[idxs], ps, grp[idxs])
        res["gate_mean"] = {g: float(gs[grp[idxs] == g].mean()) for g in ("coral", "uieb", "euvp")}
        res["secs"] = round(time.time() - t0, 1)
        print(f"[d3v2] {args.tag} [{split}] {name:24s} pooled {res['pooled']:.4f} "
              f"d={res['vs_base_pooled']['delta']:+.4f} "
              f"CI[{res['vs_base_pooled']['ci95'][0]:+.4f},{res['vs_base_pooled']['ci95'][1]:+.4f}] "
              f"p={res['vs_base_pooled']['p']:.4f} "
              f"{ {g: round(v['delta'],3) for g,v in res['groups'].items()} } "
              f"gate={ {g: round(v,2) for g,v in res['gate_mean'].items()} }", flush=True)
        return ps, gs, res

    base_head = heads.get("gate") or heads.get("mlp")
    result = {"tag": args.tag, "ckpt": str(args.ckpt), "protocol": "full",
              "train": len(tr_names), "test": len(te_names),
              "baseline": {"psnr": float(te_p0.mean()),
                           "groups": {g: float(te_p0[te_groups == g].mean())
                                      for g in ("coral", "uieb", "euvp")}},
              "domain_clf": {"holdout_bal_acc": float(best_c[0]),
                             "test_acc": float((pt.argmax(1) == yte_dom).mean()),
                             "test_p_non_euvp": {
                                 g: float(pt[te_groups == g][:, :2].sum(1).mean())
                                 for g in ("coral", "uieb", "euvp")}},
              "variants_test": {}, "holdout": {}}
    arrays = {"base": te_p0, "groups": te_groups, "names": np.array(te_names),
              "domain_probs": pt.astype(np.float32)}

    def make_variants(split):
        variants = []
        for hname, head in heads.items():
            variants.append((f"{hname}_ungated", head,
                             lambda gh, pr, gp, j: torch.ones_like(gh)))
            variants.append((f"{hname}_dom_soft", head,
                             lambda gh, pr, gp, j: (gh * torch.tensor(float(pr[:2].sum()), device=gh.device))))
            variants.append((f"{hname}_dom_hard", head,
                             lambda gh, pr, gp, j: gh * float(pr.argmax() != 2)))
            # oracle domain (uses true group, diagnostic upper bound only)
            variants.append((f"{hname}_dom_oracle", head,
                             lambda gh, pr, gp, j: gh * float(gp != "euvp")))
        return variants

    for hname, head in heads.items():
        specs = [
            (f"{hname}_ungated", lambda gh, pr, gp, j: gh),
            (f"{hname}_dom_soft", lambda gh, pr, gp, j: gh * float(pr[:2].sum())),
            (f"{hname}_dom_hard", lambda gh, pr, gp, j: gh * float(pr.argmax() != 2)),
            (f"{hname}_dom_oracle", lambda gh, pr, gp, j: gh * float(gp != "euvp")),
        ]
        for vname, gate_fn in specs:
            _, _, res_h = eval_variant(vname, head, gate_fn, split="holdout")
            result["holdout"][vname] = {"pooled": res_h["pooled"], "delta": res_h["delta"],
                                        "groups": {g: v["delta"] for g, v in res_h["groups"].items()}}
            tps, tgs, res_t = eval_variant(vname, head, gate_fn, split="test")
            result["variants_test"][vname] = res_t
            arrays[f"{vname}_psnr"] = tps
            arrays[f"{vname}_gate"] = tgs

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    if args.npz:
        np.savez_compressed(args.npz, **arrays)
    print(f"[d3v2] saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
