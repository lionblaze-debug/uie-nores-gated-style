"""D6: exact ensemble extension + domain-gate hardening (cached NORES).

Follow-up to D5:
  * D5 best exact: ens4(mlp42,mlp123,wide,pca) x pdom = 24.279 (+0.142);
    its EUVP loss is concentrated in ~33 misclassified EUVP images, and a
    better domain gate (oracle close-EUVP) is worth +0.043 pooled.
  * D5 rel2 (stats/disagreement features) did not beat dom-soft; drop it.
This script:
  1. adds the PSNR-finetuned head to the ensemble (ens5);
  2. trains a K-seed ensemble of the frozen-feature domain classifier;
  3. evaluates exact gated variants: ungated / soft pdom / thresholded pdom
     (tau chosen on holdout) / pdom^gamma;
  4. reports exact test deltas and saves per-image arrays.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parents[1] / "data" / "video131", HERE.parents[1] / "scripts"):
    if str(_p) not in sys.path and Path(_p).exists():
        sys.path.insert(0, str(_p))

from probe_affine_ceiling import psnr_per_image  # noqa: E402
from probe_gated_style import GatedStyleHead, apply_style  # noqa: E402
from probe_gated_style_full import summarize  # noqa: E402
from probe_gated_style_full2 import DomainClf  # noqa: E402
from probe_style_v2 import raw_matrix, style_only_head  # noqa: E402
from probe_style_extra import LowRankStyleHead  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--heads42", type=Path, required=True)
    ap.add_argument("--heads123", type=Path, required=True)
    ap.add_argument("--heads_extra", type=Path, required=True)
    ap.add_argument("--heads_d5", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--npz", type=Path, default=None)
    ap.add_argument("--tag", default="nores")
    ap.add_argument("--holdout_frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--k-dom", type=int, default=5)
    ap.add_argument("--dom-epochs", type=int, default=60)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    t0 = time.time()

    print(f"[d6] loading cache {args.cache}", flush=True)
    c = torch.load(args.cache, map_location="cpu", weights_only=False)
    tr_names = list(c["tr_names"]); tr_groups = np.array(c["tr_groups"])
    te_names = list(c["te_names"]); te_groups = np.array(c["te_groups"])
    tr_X = c["tr_X"].astype(np.float32); te_X = c["te_X"].astype(np.float32)
    tr_y0, tr_gt, tr_p0 = c["tr_y0"], c["tr_gt"], c["tr_p0"].astype(np.float64)
    te_y0, te_gt, te_p0 = c["te_y0"], c["te_gt"], c["te_p0"].astype(np.float64)
    print(f"[d6] cache loaded {time.time()-t0:.0f}s train={len(tr_names)} test={len(te_names)}", flush=True)

    c42 = torch.load(args.heads42, map_location="cpu", weights_only=False)
    c123 = torch.load(args.heads123, map_location="cpu", weights_only=False)
    cex = torch.load(args.heads_extra, map_location="cpu", weights_only=False)
    cd5 = torch.load(args.heads_d5, map_location="cpu", weights_only=False)
    xm = np.asarray(c42["xm"], dtype=np.float32); xs = np.asarray(c42["xs"], dtype=np.float32)
    d_in = int(tr_X.shape[1])
    Ztr = torch.from_numpy(((tr_X - xm) / xs).astype(np.float32))
    Zte = torch.from_numpy(((te_X - xm) / xs).astype(np.float32))

    heads = {}
    heads["mlp42"] = style_only_head(c42["methods"]["mlp"], d_in, 256, device)
    heads["mlp123"] = style_only_head(c123["methods"]["mlp"], d_in, 256, device)
    hw = GatedStyleHead(d_in, hid=512, use_gate=False); hw.load_state_dict(cex["wide"]); heads["wide"] = hw.to(device).eval()
    hp = LowRankStyleHead(d_in, cex["basis"].float(), hid=256); hp.load_state_dict(cex["pca"]); heads["pca"] = hp.to(device).eval()
    hm = GatedStyleHead(d_in, hid=256, use_gate=False); hm.load_state_dict(cd5["mse"]); heads["mlp_mse"] = hm.to(device).eval()
    raws_tr = {k: raw_matrix(h, Ztr, device) for k, h in heads.items()}
    raws_te = {k: raw_matrix(h, Zte, device) for k, h in heads.items()}
    print(f"[d6] raw heads ready {list(heads)} ({time.time()-t0:.0f}s)", flush=True)

    ens_defs = {
        "ens4": ["mlp42", "mlp123", "wide", "pca"],
        "ens5": ["mlp42", "mlp123", "wide", "pca", "mlp_mse"],
        "ens3": ["mlp42", "mlp123", "mlp_mse"],
        "ens4m": ["mlp42", "mlp123", "wide", "mlp_mse"],
    }
    for en, mem in ens_defs.items():
        raws_tr[en] = np.mean([raws_tr[m] for m in mem], 0).astype(np.float32)
        raws_te[en] = np.mean([raws_te[m] for m in mem], 0).astype(np.float32)

    # holdout split identical to D3/D4/D5
    rng2 = np.random.default_rng(0)
    hold = np.zeros(len(tr_names), dtype=bool)
    for gname in ("coral", "uieb", "euvp"):
        ids = np.where(tr_groups == gname)[0]
        if len(ids) == 0:
            continue
        rng2.shuffle(ids)
        hold[ids[:max(1, int(args.holdout_frac * len(ids)))]] = True
    fit_idx = np.where(~hold)[0]; hold_idx = np.where(hold)[0]

    # ---------------- domain classifier ensemble ----------------
    gmap = {"coral": 0, "uieb": 1, "euvp": 2}
    ytr_dom = np.array([gmap[g] for g in tr_groups]); yte_dom = np.array([gmap[g] for g in te_groups])
    K = 1 if args.smoke else args.k_dom
    de = 12 if args.smoke else args.dom_epochs
    cnt = np.array([max(1, (ytr_dom[fit_idx] == k).sum()) for k in range(3)], dtype=np.float32)
    w_cls = torch.tensor(cnt.sum() / (3.0 * cnt), device=device)
    sum_h = np.zeros((len(hold_idx), 3), dtype=np.float64)
    sum_t = np.zeros((len(te_names), 3), dtype=np.float64)
    clf_infos = []
    for kk in range(K):
        torch.manual_seed(args.seed + 1000 + 97 * kk)
        clf = DomainClf(d_in).to(device)
        opt = torch.optim.AdamW(clf.parameters(), lr=1e-3, weight_decay=1e-2)
        best = (-1e9, None, -1, 0.0)
        for ep in range(de):
            clf.train()
            perm = torch.randperm(len(fit_idx))
            for s in range(0, len(perm), 64):
                gi = fit_idx[perm[s:s + 64].numpy()]
                loss = F.cross_entropy(clf(Ztr[gi].to(device)),
                                        torch.tensor(ytr_dom[gi], dtype=torch.long, device=device),
                                        weight=w_cls)
                opt.zero_grad(); loss.backward(); opt.step()
            if ep % 4 == 3 or ep == de - 1:
                clf.eval()
                with torch.no_grad():
                    lh = clf(Ztr[hold_idx].to(device))
                    ah = lh.argmax(1).cpu().numpy(); yh = ytr_dom[hold_idx]
                    bal = float(np.mean([(ah[yh == k] == k).mean()
                                         for k in range(3) if (yh == k).any()]))
                    acc = float((ah == yh).mean())
                if bal > best[0]:
                    best = (bal, {k2: v.detach().clone() for k2, v in clf.state_dict().items()}, ep, acc)
        if best[1] is not None:
            clf.load_state_dict(best[1])
        clf.eval()
        with torch.no_grad():
            ph = F.softmax(clf(Ztr[hold_idx].to(device)), 1).cpu().numpy()
            pt = F.softmax(clf(Zte.to(device)), 1).cpu().numpy()
        sum_h += ph; sum_t += pt
        ta = float((pt.argmax(1) == yte_dom).mean())
        clf_infos.append({"k": kk, "hold_bal": float(best[0]), "hold_acc": float(best[3]), "test_acc": ta})
        print(f"  [dom clf {kk}] hold_bal={best[0]:.3f} test_acc={ta:.3f} ({time.time()-t0:.0f}s)", flush=True)
    ph_m = sum_h / K; pt_m = sum_t / K
    pdom_h = ph_m[:, :2].sum(1).astype(np.float32)
    pdom_t = pt_m[:, :2].sum(1).astype(np.float32)
    ens_acc = float((pt_m.argmax(1) == yte_dom).mean())
    print(f"[d6] dom ensemble K={K} hold_bal={(ph_m.argmax(1)==ytr_dom[hold_idx]).mean():.3f} "
          f"test_acc={ens_acc:.3f} pdom_euvp>0.5={int((pdom_t[te_groups=='euvp']>0.5).sum())} "
          f"({time.time()-t0:.0f}s)", flush=True)

    # ---------------- exact evaluation helpers ----------------
    P0_h = tr_p0[hold_idx]; G_h = tr_groups[hold_idx]

    def eval_variant(raws_tr_key, raws_te_key, g_h, g_t, split):
        if split == "test":
            idxs = np.arange(len(te_names)); Y0, GT, P0, grp, g = te_y0, te_gt, te_p0, te_groups, g_t
            raw_arr = raws_te[raws_te_key]
        else:
            idxs = np.arange(len(hold_idx)); Y0, GT, P0, grp, g = tr_y0, tr_gt, P0_h, G_h, g_h
            raw_arr = raws_tr[raws_tr_key][hold_idx]
        ps = np.empty(len(idxs), dtype=np.float64)
        for j in idxs:
            y0i = Y0[hold_idx[j]] if split == "holdout" else Y0[j]
            gti = GT[hold_idx[j]] if split == "holdout" else GT[j]
            raw = torch.from_numpy(raw_arr[j]).unsqueeze(0).to(device)
            gv = torch.tensor([float(g[j])], device=device)
            out = apply_style(y0i.float().unsqueeze(0).to(device), raw, gv)
            ps[j] = float(psnr_per_image(out, gti.float().unsqueeze(0).to(device))[0])
        res = summarize(P0, ps, grp)
        res["gate_mean"] = {gr: float(g[grp == gr].mean()) for gr in ("coral", "uieb", "euvp")}
        return ps, res

    def log(name, res, split):
        print(f"[d6] {split:7s} {name:26s} pooled {res['pooled']:.4f} "
              f"d={res['vs_base_pooled']['delta']:+.4f} "
              f"CI[{res['vs_base_pooled']['ci95'][0]:+.4f},{res['vs_base_pooled']['ci95'][1]:+.4f}] "
              f"p={res['vs_base_pooled']['p']:.4f} "
              f"{ {g: round(v['delta'], 3) for g, v in res['groups'].items()} }", flush=True)

    # choose threshold tau on holdout for ens5 with domain-ensemble pdom
    if args.smoke:
        tau_grid = (0.5,)
    else:
        tau_grid = (0.5, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995)
    tau_table = []
    for tau in tau_grid:
        gh = (pdom_h >= tau).astype(np.float32)
        _, rh = eval_variant("ens5", "ens5", gh, gh, "holdout")
        bal = float(np.mean([v["delta"] for v in rh["groups"].values()]))
        tau_table.append((float(tau), bal, float(rh["pooled"]), float(rh["vs_base_pooled"]["delta"])))
        print(f"  [tau holdout] tau={tau} bal_delta={bal:+.4f} pooled={rh['pooled']:.4f}", flush=True)
    best_tau = max(tau_table, key=lambda x: x[1])[0]
    print(f"[d6] best tau on holdout: {best_tau}", flush=True)

    ones_h = np.ones(len(hold_idx), dtype=np.float32); ones_t = np.ones(len(te_names), dtype=np.float32)

    # gate functions
    gate_h = {
        "one": ones_h,
        "dom": pdom_h,
        "dom_tau": (pdom_h >= best_tau).astype(np.float32),
        "dom_g4": pdom_h ** 4,
        "dom_g8": pdom_h ** 8,
    }
    gate_t = {
        "one": ones_t,
        "dom": pdom_t,
        "dom_tau": (pdom_t >= best_tau).astype(np.float32),
        "dom_g4": pdom_t ** 4,
        "dom_g8": pdom_t ** 8,
    }
    specs = [
        ("mlp42_ungated", "mlp42", "mlp42", "one"),
        ("mlp42_dom_soft", "mlp42", "mlp42", "dom"),
        ("ens4_ungated", "ens4", "ens4", "one"),
        ("ens4_dom_soft", "ens4", "ens4", "dom"),
        ("ens5_ungated", "ens5", "ens5", "one"),
        ("ens5_dom_soft", "ens5", "ens5", "dom"),
        ("ens5_dom_tau", "ens5", "ens5", "dom_tau"),
        ("ens5_dom_g4", "ens5", "ens5", "dom_g4"),
        ("ens5_dom_g8", "ens5", "ens5", "dom_g8"),
        ("ens3_ungated", "ens3", "ens3", "one"),
        ("ens3_dom_tau", "ens3", "ens3", "dom_tau"),
        ("ens4m_ungated", "ens4m", "ens4m", "one"),
        ("ens4m_dom_tau", "ens4m", "ens4m", "dom_tau"),
    ]
    if args.smoke:
        specs = specs[:6]

    results = {
        "tag": args.tag, "protocol": "full", "test": len(te_names), "train": len(tr_names),
        "config": {"k_dom": K, "dom_epochs": de, "seed": args.seed, "best_tau": float(best_tau)},
        "baseline": {"psnr": float(te_p0.mean()),
                     "groups": {g: float(te_p0[te_groups == g].mean()) for g in ("coral", "uieb", "euvp")}},
        "domain_clf": {"members": clf_infos, "ens_test_acc": ens_acc,
                       "ens_pdom_by_group": {g: float(pdom_t[te_groups == g].mean())
                                             for g in ("coral", "uieb", "euvp")},
                       "euvp_fp_gt_0.5": int((pdom_t[te_groups == "euvp"] > 0.5).sum())},
        "tau_table_holdout": tau_table,
        "ensembles": ens_defs,
        "variants_test": {}, "variants_holdout": {},
    }
    arrays = {"groups": te_groups, "names": np.array(te_names), "base": te_p0,
              "pdom": pdom_t, "hold_pdom": pdom_h, "hold_groups": G_h, "hold_base": P0_h}

    for name, rk, tk, gname in specs:
        ps_t, r_t = eval_variant(rk, tk, gate_h[gname], gate_t[gname], "test")
        results["variants_test"][name] = r_t
        arrays[f"{name}_psnr"] = ps_t
        arrays[f"{name}_gate"] = gate_t[gname]
        log(name, r_t, "test")
        _, r_h = eval_variant(rk, tk, gate_h[gname], gate_t[gname], "holdout")
        results["variants_holdout"][name] = {"pooled": r_h["pooled"],
                                             "delta": r_h["vs_base_pooled"]["delta"],
                                             "groups": {g: v["delta"] for g, v in r_h["groups"].items()}}

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"[d6] saved {args.out}", flush=True)
    if args.npz:
        np.savez_compressed(args.npz, **arrays)
        print(f"[d6] saved {args.npz}", flush=True)


if __name__ == "__main__":
    main()
