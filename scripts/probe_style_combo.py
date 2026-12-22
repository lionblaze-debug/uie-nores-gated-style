"""P10: quick (open-gate only) combination check for protected heads.

Uses heads saved by probe_style_protect.py + existing ens5 heads, evaluates
a handful of ensembles on the 170 open-gate test / 127 open-gate holdout
images (PSNR only).  No retraining, cache reused.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parents[1] / "data" / "video131", HERE.parents[1] / "scripts"):
    if str(_p) not in sys.path and Path(_p).exists():
        sys.path.insert(0, str(_p))

from probe_affine_ceiling import psnr_per_image  # noqa: E402
from probe_gated_style import GatedStyleHead, apply_style  # noqa: E402
from probe_style_v2 import raw_matrix, style_only_head  # noqa: E402
from probe_style_extra import LowRankStyleHead  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--heads42", type=Path, required=True)
    ap.add_argument("--heads123", type=Path, required=True)
    ap.add_argument("--heads_extra", type=Path, required=True)
    ap.add_argument("--heads_d5", type=Path, required=True)
    ap.add_argument("--heads_p9", type=Path, required=True)
    ap.add_argument("--d6_npz", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--npz", type=Path, default=None)
    ap.add_argument("--tau", type=float, default=0.8)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    c = torch.load(args.cache, map_location="cpu", weights_only=False)
    tr_names = list(c["tr_names"]); tr_groups = np.array(c["tr_groups"])
    te_names = list(c["te_names"]); te_groups = np.array(c["te_groups"])
    tr_X = c["tr_X"].astype(np.float32); te_X = c["te_X"].astype(np.float32)
    tr_y0, tr_gt, tr_p0 = c["tr_y0"], c["tr_gt"], c["tr_p0"].astype(np.float64)
    te_y0, te_gt, te_p0 = c["te_y0"], c["te_gt"], c["te_p0"].astype(np.float64)
    print(f"[p10] cache loaded {time.time()-t0:.0f}s", flush=True)

    c42 = torch.load(args.heads42, map_location="cpu", weights_only=False)
    c123 = torch.load(args.heads123, map_location="cpu", weights_only=False)
    cex = torch.load(args.heads_extra, map_location="cpu", weights_only=False)
    cd5 = torch.load(args.heads_d5, map_location="cpu", weights_only=False)
    cp9 = torch.load(args.heads_p9, map_location="cpu", weights_only=False)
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
    for k, sd in cp9.items():
        h = GatedStyleHead(d_in, hid=256, use_gate=False)
        h.load_state_dict(sd); heads["p9_" + k] = h.to(device).eval()
    raws = {k: (raw_matrix(h, Ztr, device), raw_matrix(h, Zte, device)) for k, h in heads.items()}
    print(f"[p10] raws ready ({time.time()-t0:.0f}s)", flush=True)

    # holdout split identical
    rng2 = np.random.default_rng(0)
    hold = np.zeros(len(tr_names), dtype=bool)
    for gname in ("coral", "uieb", "euvp"):
        ids = np.where(tr_groups == gname)[0]
        if len(ids) == 0:
            continue
        rng2.shuffle(ids)
        hold[ids[:max(1, int(0.1 * len(ids)))]] = True
    hold_idx = np.where(hold)[0]
    z6 = np.load(args.d6_npz, allow_pickle=True)
    pdom_t = z6["pdom"].astype(np.float32); pdom_h = z6["hold_pdom"].astype(np.float32)
    assert np.allclose(tr_p0[hold_idx], z6["hold_base"])
    open_t = np.where(pdom_t >= args.tau)[0]
    open_h = np.where(pdom_h >= args.tau)[0]

    base5 = ["mlp42", "mlp123", "wide", "pca", "mlp_mse"]
    combos = {
        "ens5": base5,
        "neg_repl42": ["p9_neg", "mlp123", "wide", "pca", "mlp_mse"],
        "neg_repl2": ["p9_neg", "p9_delta", "wide", "pca", "mlp_mse"],
        "neg_comb_repl2": ["p9_neg", "p9_comb", "wide", "pca", "mlp_mse"],
        "ens6_neg": base5 + ["p9_neg"],
        "ens6_comb": base5 + ["p9_comb"],
        "ens7_neg_comb": base5 + ["p9_neg", "p9_comb"],
        "ens5_prot4": ["p9_neg", "p9_delta", "p9_easy", "p9_comb", "mlp_mse"],
    }

    def run_split(open_ids, Y0, GT, p0, grp, te_side):
        # precompute average raw per combo for open images
        raw_c = {}
        for cn, members in combos.items():
            mat = np.mean([raws[m][1 if te_side else 0] for m in members], 0).astype(np.float32)
            if not te_side:
                mat = mat[hold_idx]
            raw_c[cn] = mat
        out = {}
        for cn in combos:
            ps = p0.copy()
            mat = raw_c[cn]
            with torch.inference_mode():
                for j in open_ids:
                    y0 = Y0[j].float().unsqueeze(0).to(device)
                    gt = GT[j].float().unsqueeze(0).to(device)
                    raw = torch.from_numpy(mat[j]).unsqueeze(0).to(device)
                    out_img = apply_style(y0, raw, None)
                    ps[j] = float(psnr_per_image(out_img, gt)[0])
            d = ps - p0
            out[cn] = {"pooled": float(ps.mean()), "delta": float(d.mean()),
                       "groups": {g: float(d[grp == g].mean()) for g in ("coral", "uieb", "euvp")},
                       "ps": ps.astype(np.float64)}
            print(f"[p10] {'test' if te_side else 'hold'} {cn:16s} pooled {ps.mean():.4f} d={d.mean():+.4f} "
                  f"coral {d[grp=='coral'].mean():+.3f} uieb {d[grp=='uieb'].mean():+.3f} euvp {d[grp=='euvp'].mean():+.3f}", flush=True)
        return out

    res_t = run_split(open_t, te_y0, te_gt, te_p0, te_groups, True)
    res_h = run_split(open_h, [tr_y0[i] for i in hold_idx], [tr_gt[i] for i in hold_idx],
                      tr_p0[hold_idx], tr_groups[hold_idx], False)
    print(f"[p10] done {time.time()-t0:.0f}s", flush=True)
    summary = {cn: {"test": {k: v for k, v in res_t[cn].items() if k != "ps"},
                    "holdout": {k: v for k, v in res_h[cn].items() if k != "ps"}} for cn in combos}
    summary["_config"] = {"tau": args.tau, "open_test": int(len(open_t)), "open_hold": int(len(open_h))}
    args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if args.npz:
        arrays = {"base": te_p0, "groups": te_groups, "names": np.array(te_names)}
        for cn in combos:
            arrays[f"{cn}_psnr"] = res_t[cn]["ps"]
        np.savez_compressed(args.npz, **arrays)
    print("saved", args.out)


if __name__ == "__main__":
    main()
