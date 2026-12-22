"""D9: training-side protection of easy / already-good samples.

Hypothesis from D8: the remaining EUVP loss comes from 13 open-gate images
whose y0 already matches GT (median base PSNR 26.1); any affine shift hurts.
Attempt: re-train the style MLP with per-sample weights derived from training
diagnostics (no test labels):
  * neg   : downweight samples whose OOF full-image DeltaPSNR <= 0.02 (w=0.25)
  * delta : weight proportional to clipped positive OOF DeltaPSNR (0.15..1)
  * easy  : downweight high base-PSNR samples (top 30%, linearly to 0.25)
  * comb  : product easy*neg (floor 0.1)
All heads use the D3/D4 recipe (L1 + 0.1 grad, 40 epochs, holdout early stop).
Evaluation uses the fixed D6 domain gate (tau=0.8, pdom from d6_nores.npz) and
only evaluates the open-gate images (176 test / ~29 holdout), so screening is
cheap.  Reports each head alone and ens5+head.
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
from probe_gated_style_full import batch_crops  # noqa: E402
from probe_style_v2 import raw_matrix, style_only_head  # noqa: E402
from probe_style_extra import LowRankStyleHead  # noqa: E402
from train_rgb_v7 import gradient_loss  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--heads42", type=Path, required=True)
    ap.add_argument("--heads123", type=Path, required=True)
    ap.add_argument("--heads_extra", type=Path, required=True)
    ap.add_argument("--heads_d5", type=Path, required=True)
    ap.add_argument("--oof_npz", type=Path, required=True)
    ap.add_argument("--d6_npz", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--npz", type=Path, default=None)
    ap.add_argument("--save_heads", type=Path, default=None)
    ap.add_argument("--tag", default="nores")
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--tau", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    t0 = time.time()

    print(f"[p9] loading cache {args.cache}", flush=True)
    c = torch.load(args.cache, map_location="cpu", weights_only=False)
    tr_names = list(c["tr_names"]); tr_groups = np.array(c["tr_groups"])
    te_names = list(c["te_names"]); te_groups = np.array(c["te_groups"])
    tr_X = c["tr_X"].astype(np.float32); te_X = c["te_X"].astype(np.float32)
    tr_y0, tr_gt, tr_p0 = c["tr_y0"], c["tr_gt"], c["tr_p0"].astype(np.float64)
    te_y0, te_gt, te_p0 = c["te_y0"], c["te_gt"], c["te_p0"].astype(np.float64)
    print(f"[p9] cache loaded {time.time()-t0:.0f}s train={len(tr_names)} test={len(te_names)}", flush=True)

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
    ens_members = ["mlp42", "mlp123", "wide", "pca", "mlp_mse"]
    ens5_tr = np.mean([raws_tr[k] for k in ens_members], 0).astype(np.float32)
    ens5_te = np.mean([raws_te[k] for k in ens_members], 0).astype(np.float32)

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

    oof = np.load(args.oof_npz, allow_pickle=True)["oof_delta"].astype(np.float64)
    assert len(oof) == len(tr_names)
    z6 = np.load(args.d6_npz, allow_pickle=True)
    pdom_t = z6["pdom"].astype(np.float32)
    pdom_h = z6["hold_pdom"].astype(np.float32)
    assert len(pdom_t) == len(te_names)
    assert np.allclose(tr_p0[hold_idx], z6["hold_base"]), "holdout split mismatch"

    # ---------------- per-sample weights on fit_idx ----------------
    w = {}
    oof_f = oof[fit_idx]
    p0_f = tr_p0[fit_idx]
    q70, q90 = np.quantile(p0_f, [0.70, 0.90])
    print(f"[p9] fit OOF delta quantiles {np.round(np.quantile(oof_f, [0.1,0.25,0.5,0.75,0.9]),3)} "
          f"pos_frac={float((oof_f>0.02).mean()):.3f}", flush=True)
    print(f"[p9] fit base PSNR quantiles {np.round(np.quantile(p0_f, [0.1,0.5,0.7,0.9,0.95,0.99]),2)}", flush=True)

    w_neg = np.where(oof_f > 0.02, 1.0, 0.25).astype(np.float32)
    w_delta = (0.15 + 0.85 * np.clip(oof_f / 0.3, 0.0, 1.0)).astype(np.float32)
    w_easy = np.ones(len(fit_idx), dtype=np.float32)
    hi = p0_f > q70
    w_easy[hi] = np.clip(1.0 - (p0_f[hi] - q70) / max(q90 - q70, 1e-6) * 0.75, 0.25, 1.0)
    w_comb = np.maximum(w_easy * w_neg, 0.1).astype(np.float32)
    w_all = {"neg": w_neg, "delta": w_delta, "easy": w_easy, "comb": w_comb}
    for k, v in w_all.items():
        print(f"[p9] weights {k}: mean={v.mean():.3f} min={v.min():.2f} max={v.max():.2f}", flush=True)
    idx_pos = {int(g): p for p, g in enumerate(fit_idx)}

    if args.smoke:
        args.epochs = 3
        w_all = {"neg": w_neg}

    # evaluation sets (open-gate only)
    open_t = np.where(pdom_t >= args.tau)[0]
    open_h = np.where(pdom_h >= args.tau)[0]   # positions in hold_idx
    print(f"[p9] open-gate test={len(open_t)} holdout={len(open_h)}", flush=True)

    def eval_raws(raw_te_mat, raw_tr_mat):
        # test
        ps_t = te_p0.copy()
        for j in open_t:
            y0 = te_y0[j].float().unsqueeze(0).to(device)
            gt = te_gt[j].float().unsqueeze(0).to(device)
            raw = torch.from_numpy(raw_te_mat[j]).unsqueeze(0).to(device)
            out = apply_style(y0, raw, None)
            ps_t[j] = float(psnr_per_image(out, gt)[0])
        # holdout
        ps_h = tr_p0[hold_idx].copy()
        for kp in open_h:
            j = int(hold_idx[kp])
            y0 = tr_y0[j].float().unsqueeze(0).to(device)
            gt = tr_gt[j].float().unsqueeze(0).to(device)
            raw = torch.from_numpy(raw_tr_mat[j]).unsqueeze(0).to(device)
            out = apply_style(y0, raw, None)
            ps_h[kp] = float(psnr_per_image(out, gt)[0])

        def summ(base, ps, grp):
            d = ps - base
            return {"pooled": float(ps.mean()), "delta": float(d.mean()),
                    "groups": {g: float(d[grp == g].mean()) for g in ("coral", "uieb", "euvp")}}
        return {"test": summ(te_p0, ps_t, te_groups),
                "holdout": summ(tr_p0[hold_idx], ps_h, tr_groups[hold_idx])}, ps_t

    res = {"tag": args.tag, "baseline_test": float(te_p0.mean()), "tau": args.tau,
           "open_test": int(len(open_t)), "open_hold": int(len(open_h)),
           "ensemble_ref": eval_raws(ens5_te, ens5_tr)[0], "heads": {}}
    print(f"[p9] ens5 ref: test {res['ensemble_ref']['test']['pooled']:.4f} "
          f"(d={res['ensemble_ref']['test']['delta']:+.4f}) "
          f"hold {res['ensemble_ref']['holdout']['pooled']:.4f} "
          f"(d={res['ensemble_ref']['holdout']['delta']:+.4f})", flush=True)

    new_heads = {}
    arrays = {"groups": te_groups, "names": np.array(te_names),
              "base": te_p0, "pdom": pdom_t}
    for name, wf in w_all.items():
        torch.manual_seed(args.seed + 900 + 17 * len(new_heads))
        head = GatedStyleHead(d_in, hid=256, use_gate=False).to(device)
        opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-3)
        rngt = np.random.default_rng(args.seed + 901 + 17 * len(new_heads))
        best = (-1e9, None, -1)
        for ep in range(args.epochs):
            head.train()
            perm = rngt.permutation(fit_idx)
            for s in range(0, len(perm), args.batch):
                gi = perm[s:s + args.batch]
                yb, gb = batch_crops(tr_y0, tr_gt, gi, args.crop, rngt, device)
                wb = torch.from_numpy(wf[[idx_pos[i] for i in gi]]).to(device)
                raw, g = head(Ztr[gi].to(device))
                out = apply_style(yb, raw, g)
                l1 = F.l1_loss(out, gb, reduction="none").mean(dim=(1, 2, 3))
                loss = (wb * l1).mean() + 0.1 * wb.mean() * gradient_loss(out, gb)
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0); opt.step()
            if ep % 2 == 1 or ep == args.epochs - 1:
                hp = tr_p0[hold_idx].copy()
                head.eval()
                with torch.inference_mode():
                    for kp in open_h:
                        j = int(hold_idx[kp])
                        raw, _ = head(Ztr[j:j + 1].to(device))
                        out = apply_style(tr_y0[j].float().unsqueeze(0).to(device), raw, None)
                        hp[kp] = float(psnr_per_image(out, tr_gt[j].float().unsqueeze(0).to(device))[0])
                hm = float(hp.mean())
                if hm > best[0]:
                    best = (hm, {k: v.detach().clone() for k, v in head.state_dict().items()}, ep)
        if best[1] is not None:
            head.load_state_dict(best[1])
        head.eval()
        new_heads[name] = head
        r_te = raw_matrix(head, Zte, device)
        r_tr = raw_matrix(head, Ztr, device)
        alone, ps_t = eval_raws(r_te, r_tr)
        ens_te = ((ens5_te * 5.0) + r_te) / 6.0
        ens_tr = ((ens5_tr * 5.0) + r_tr) / 6.0
        ens6, _ = eval_raws(ens_te.astype(np.float32), ens_tr.astype(np.float32))
        res["heads"][name] = {"weight_mean": float(wf.mean()), "best_hold_psnr_earlystop": best[0],
                              "best_ep": int(best[2] + 1), "alone": alone, "ens6": ens6}
        arrays[f"{name}_alone_psnr"] = ps_t
        for split_name, dct in (("alone", alone), ("ens6", ens6)):
            t = dct["test"]
            print(f"[p9] {name:5s} {split_name:5s} test {t['pooled']:.4f} (d={t['delta']:+.4f}) "
                  f"coral {t['groups']['coral']:+.3f} uieb {t['groups']['uieb']:+.3f} euvp {t['groups']['euvp']:+.3f} | "
                  f"hold {dct['holdout']['pooled']:.4f} (d={dct['holdout']['delta']:+.4f})", flush=True)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"[p9] saved {args.out}", flush=True)
    if args.npz:
        np.savez_compressed(args.npz, **arrays)
        print(f"[p9] saved {args.npz}", flush=True)
    if args.save_heads:
        torch.save({k: v.state_dict() for k, v in new_heads.items()}, args.save_heads)
        print(f"[p9] saved {args.save_heads}", flush=True)


if __name__ == "__main__":
    main()
