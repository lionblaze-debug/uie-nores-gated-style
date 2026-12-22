"""Summarise Stage A diagnostics: paired bootstrap on npz + print band/sat JSON."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def stratified_boot(base, new, groups, n_boot=20000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(base)
    d = new - base
    pooled = np.zeros(n_boot)
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        dd = d[idx]
        pooled += dd[rng.integers(0, len(idx), size=(n_boot, len(idx)))].mean(1) * (len(idx) / n)
    delta = float(d.mean())
    lo, hi = np.percentile(pooled, [2.5, 97.5])
    p = float(2.0 * min((pooled <= 0).mean(), (pooled >= 0).mean()))
    return delta, (float(lo), float(hi)), p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", type=Path, required=True)
    ap.add_argument("--json", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=20000)
    args = ap.parse_args()

    z = np.load(args.npz, allow_pickle=True)
    groups = z["groups"].astype(str)
    names = z["names"].astype(str)
    print("keys:", [k for k in z.files if k not in ("names", "groups")])
    conds = {"base": None}
    for k in z.files:
        if k.startswith("psnr_"):
            proto, cond = k[5:].split("_", 1)
            conds.setdefault((proto, cond), k)
    protos = sorted({k[5:].split("_", 1)[0] for k in z.files if k.startswith("psnr_")})
    for proto in protos:
        base = z[f"psnr_{proto}_base"]
        print(f"\n=== {proto} (n={len(base)}) baseline pooled={base.mean():.4f} "
              + " ".join(f"{g}:{base[groups==g].mean():.4f}" for g in ("coral", "uieb", "euvp")))
        for cname in ("fdfef_off", "ssm_off", "both_off"):
            key = f"psnr_{proto}_{cname}"
            if key not in z.files:
                continue
            new = z[key]
            delta, ci, p = stratified_boot(base, new, groups, args.n_boot)
            per = []
            for g in ("coral", "uieb", "euvp"):
                i = groups == g
                dg, cig, pg = stratified_boot(base[i], new[i], np.array([g] * i.sum()),
                                              args.n_boot)
                per.append(f"{g}:{dg:+.4f} [{cig[0]:+.4f},{cig[1]:+.4f}] p={pg:.4g}")
            print(f"  {cname:11s} pooled={new.mean():.4f} d={delta:+.4f} "
                  f"CI[{ci[0]:+.4f},{ci[1]:+.4f}] p={p:.4g}")
            print("      " + " | ".join(per))

    j = json.loads(args.json.read_text(encoding="utf-8"))
    print("\n=== residual saturation (full, base residual head) ===")
    for key in ("all", "coral", "uieb", "euvp"):
        v = j["residual_saturation_full"].get(key, {})
        if v:
            print(f"  {key:5s} n={v.get('n')} mean|tanh|={v['mean_abs_t']:.3f} "
                  f"|t|>.95={v['frac_gt95']:.3f} |t|>.99={v['frac_gt99']:.3f} "
                  f"|d|>.19={v['frac_delta_gt019']:.3f} pre_out01={v['frac_pre_outside01']:.4f}")
    print("\n=== error band split y0-GT (full, model error) ===")
    for key in ("all", "coral", "uieb", "euvp"):
        v = j["error_band_split_full"].get(key, {})
        if not v:
            continue
        print(f"  {key:5s} n={v['n']} mse={v['mse']:.5f} psnr~{v['base_psnr_mean']:.2f} "
              f"bias_frac={v['bias_frac_of_mse']:.3f} "
              f"LFfrac s4/8/16={v['lf_frac_s4']:.3f}/{v['lf_frac_s8']:.3f}/{v['lf_frac_s16']:.3f} "
              f"HFfrac_s8={v['hf_frac_s8']:.3f}")
        print(f"        chroma_share={v['chroma_share_of_mse']:.3f} "
              f"chroma_lf_frac8={v['chroma_lf_frac_s8']:.3f} "
              f"luma_lf_frac8={v['luma_lf_frac_s8']:.3f} "
              f"bias|rgb|={np.round(v['mean_error_bias_rgb_abs'],3).tolist()} "
              f"LFfrac8_pooledpx={v['lf_frac_s8_pooled_pixels']:.3f}")


if __name__ == "__main__":
    main()
