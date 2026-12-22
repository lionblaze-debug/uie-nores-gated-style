"""D7: full metric suite for the best style-head config (ens5 x domain gate).

Evaluates on all 1352 full-image test pairs, using the metrics from
`test_crop_compare_full.py` (identical definitions to xbench.py):
PSNR, SSIM, LPIPS(alex), Edge-PSNR, GradSim, UIQM, UCIQE.

Variants:
  base        : y0 (frozen NORES output, cached)
  ens5_tau    : ens5 raw average, gate g = 1[pdom >= tau] (tau=0.8 from D6)
  ens5_g8     : ens5 raw average, gate g = pdom**8 (exploratory from D6)
  (optionally) ens5_soft : g = pdom

Inputs are the cached test y0/gt (d3_cache_nores.pt) and the D6 domain
probability array (d6_nores.npz), so no backbone forward is needed.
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

from probe_style_v2 import raw_matrix, style_only_head  # noqa: E402
from probe_style_extra import LowRankStyleHead  # noqa: E402
from probe_gated_style import GatedStyleHead, apply_style, stratified_boot  # noqa: E402
from test_crop_compare_full import (  # noqa: E402
    calculate_psnr, calculate_ssim, edge_psnr, gradient_similarity, uiqm, uciqe,
)

METRICS = ["psnr", "ssim", "lpips", "edge_psnr", "grad_sim", "uiqm", "uciqe"]
GROUPS = ("coral", "uieb", "euvp")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--heads42", type=Path, required=True)
    ap.add_argument("--heads123", type=Path, required=True)
    ap.add_argument("--heads_extra", type=Path, required=True)
    ap.add_argument("--heads_d5", type=Path, required=True)
    ap.add_argument("--d6_npz", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--npz", type=Path, default=None)
    ap.add_argument("--csv", type=Path, default=None)
    ap.add_argument("--tau", type=float, default=0.8)
    ap.add_argument("--variants", default="base,tau,g8",
                    help="comma list of base,tau,g8,soft")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=20000)
    ap.add_argument("--p9_heads", type=Path, default=None,
                    help="if given, replace mlp42 by the p9 protected 'neg' head")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    t0 = time.time()

    print(f"[d7] loading cache {args.cache}", flush=True)
    c = torch.load(args.cache, map_location="cpu", weights_only=False)
    te_names = list(c["te_names"]); te_groups = np.array(c["te_groups"])
    te_X = c["te_X"].astype(np.float32)
    te_y0, te_gt = c["te_y0"], c["te_gt"]
    te_p0 = c["te_p0"].astype(np.float64)
    N = len(te_names)
    if args.limit:
        N = min(N, args.limit)
    print(f"[d7] test={N} baseline_psnr={te_p0[:N].mean():.4f} ({time.time()-t0:.0f}s)", flush=True)

    c42 = torch.load(args.heads42, map_location="cpu", weights_only=False)
    c123 = torch.load(args.heads123, map_location="cpu", weights_only=False)
    cex = torch.load(args.heads_extra, map_location="cpu", weights_only=False)
    cd5 = torch.load(args.heads_d5, map_location="cpu", weights_only=False)
    xm = np.asarray(c42["xm"], dtype=np.float32); xs = np.asarray(c42["xs"], dtype=np.float32)
    d_in = int(te_X.shape[1])
    Zte = torch.from_numpy(((te_X - xm) / xs).astype(np.float32))

    heads = {}
    if args.p9_heads is not None:
        cp9 = torch.load(args.p9_heads, map_location="cpu", weights_only=False)
        h42 = GatedStyleHead(d_in, hid=256, use_gate=False)
        h42.load_state_dict(cp9["neg"]); heads["mlp42"] = h42.to(device).eval()
        print("[d8] using p9 protected 'neg' head in place of mlp42", flush=True)
    else:
        heads["mlp42"] = style_only_head(c42["methods"]["mlp"], d_in, 256, device)
    heads["mlp123"] = style_only_head(c123["methods"]["mlp"], d_in, 256, device)
    hw = GatedStyleHead(d_in, hid=512, use_gate=False); hw.load_state_dict(cex["wide"]); heads["wide"] = hw.to(device).eval()
    hp = LowRankStyleHead(d_in, cex["basis"].float(), hid=256); hp.load_state_dict(cex["pca"]); heads["pca"] = hp.to(device).eval()
    hm = GatedStyleHead(d_in, hid=256, use_gate=False); hm.load_state_dict(cd5["mse"]); heads["mlp_mse"] = hm.to(device).eval()
    members = ["mlp42", "mlp123", "wide", "pca", "mlp_mse"]
    raws = [raw_matrix(heads[m], Zte, device) for m in members]
    raw_ens = np.mean(raws, 0).astype(np.float32)
    print(f"[d7] ens5 raw ready ({time.time()-t0:.0f}s)", flush=True)

    pdom = np.load(args.d6_npz, allow_pickle=True)["pdom"].astype(np.float32)
    assert len(pdom) == len(c["te_names"]), f"pdom len {len(pdom)} vs {len(c['te_names'])}"
    gates = {"base": np.zeros(N, dtype=np.float32),
             "tau": (pdom[:N] >= args.tau).astype(np.float32),
             "g8": (pdom[:N] ** 8).astype(np.float32),
             "soft": pdom[:N]}
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    print(f"[d7] variants={variants} gates mean="
          f"{ {v: round(float(gates[v].mean()),3) for v in variants} }", flush=True)

    import lpips
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
    print(f"[d7] lpips loaded ({time.time()-t0:.0f}s)", flush=True)

    records = {v: {m: np.full(N, np.nan, dtype=np.float64) for m in METRICS} for v in variants}

    with torch.inference_mode():
        for j in range(N):
            y0 = te_y0[j].float().unsqueeze(0).to(device)
            gt = te_gt[j].float().unsqueeze(0).to(device)
            raw = torch.from_numpy(raw_ens[j]).unsqueeze(0).to(device)
            outs = {}
            for v in variants:
                if v == "base":
                    pred = y0
                else:
                    gv = torch.tensor([float(gates[v][j])], device=device)
                    pred = apply_style(y0, raw, gv)
                pred = pred.clamp(0.0, 1.0)
                pred_c = pred[:, :, :gt.shape[2], :gt.shape[3]]
                p_np = pred_c[0].permute(1, 2, 0).cpu().numpy()
                rec = records[v]
                rec["psnr"][j] = calculate_psnr(pred_c, gt)
                rec["ssim"][j] = calculate_ssim(pred_c, gt)
                rec["lpips"][j] = float(lpips_fn(pred_c * 2 - 1, gt * 2 - 1).item())
                rec["edge_psnr"][j] = edge_psnr(pred_c, gt)
                rec["grad_sim"][j] = gradient_similarity(pred_c, gt)
                rec["uiqm"][j] = uiqm(p_np)
                rec["uciqe"][j] = uciqe(p_np)
            if (j + 1) % 25 == 0 or j + 1 == N:
                el = time.time() - t0
                eta = el / (j + 1) * (N - j - 1)
                print(f"  [{j+1}/{N}] {el:.0f}s eta {eta:.0f}s", flush=True)

    groups = te_groups[:N]
    summary = {"tag": "d7_metric_full", "n": N, "tau": args.tau, "variants": variants,
               "seconds": round(time.time() - t0, 1), "metrics": {}}
    for m in METRICS:
        msum = {"pooled": {}, "groups": {}}
        base_arr = records["base"][m]
        for v in variants:
            arr = records[v][m]
            msum["pooled"][v] = {"mean": float(np.nanmean(arr))}
            if v != "base":
                d = arr - base_arr
                boot = stratified_boot(np.nan_to_num(base_arr, nan=0.0),
                                       np.nan_to_num(arr, nan=0.0), groups, args.n_boot)
                msum["pooled"][v].update({
                    "delta": float(np.nanmean(d)),
                    "ci95": [float(x) for x in boot["ci95"]],
                    "p": float(boot["p"]),
                })
        for g in GROUPS:
            idx = groups == g
            gd = {}
            for v in variants:
                arr = records[v][m][idx]
                ent = {"mean": float(np.nanmean(arr))}
                if v != "base":
                    ent["delta"] = float(np.nanmean(arr - base_arr[idx]))
                gd[v] = ent
            msum["groups"][g] = gd
        summary["metrics"][m] = msum
        print(f"[d7] {m:10s} " + "  ".join(
            f"{v}={msum['pooled'][v]['mean']:.4f}"
            + (f" ({msum['pooled'][v]['delta']:+.4f})" if v != "base" else "")
            for v in variants), flush=True)

    print("[d7] group detail:", flush=True)
    for m in METRICS:
        for g in GROUPS:
            print(f"   {m:10s} {g:5s} " + "  ".join(
                f"{v}={summary['metrics'][m]['groups'][g][v]['mean']:.4f}" for v in variants), flush=True)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[d7] saved {args.out}", flush=True)
    if args.npz:
        arrays = {"groups": groups, "names": np.array(te_names[:N])}
        for v in variants:
            for m in METRICS:
                arrays[f"{v}_{m}"] = records[v][m]
        np.savez_compressed(args.npz, **arrays)
        print(f"[d7] saved {args.npz}", flush=True)
    if args.csv:
        import csv
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        cols = ["group", "name"]
        for v in variants:
            for m in METRICS:
                cols.append(f"{v}_{m}")
        with open(args.csv, "w", newline="", encoding="utf-8") as fh:
            wr = csv.writer(fh); wr.writerow(cols)
            for j in range(N):
                row = [str(groups[j]), te_names[j]]
                for v in variants:
                    for m in METRICS:
                        row.append(f"{records[v][m][j]:.6f}")
                wr.writerow(row)
        print(f"[d7] saved {args.csv}", flush=True)


if __name__ == "__main__":
    main()
