"""D8: diagnosis of residual errors of ens5 + domain gate.

Local, offline analysis (no model forward): combines D6/D7 cached per-image
arrays with basic image statistics computed from the test images on disk.
Outputs:
  * diagnose_style_errors.json  (aggregate stats / rules / correlations)
  * diagnose_style_errors_fp.csv (22 EUVP false positives, sorted by pdom)
  * diagnose_style_errors_all.csv (per-image summary for all 1352 test images)
  * diagnose_fp_montage.jpg     (contact sheet of EUVP FPs vs neighbours)
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path("D:/RDK")
PHYS = ROOT / "experiments/results/phys"
DATA = ROOT / "data/video131/enhance_dataset/test"


def image_stats(path: Path, size: int = 128):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    x = np.asarray(im.resize((size, size), Image.BILINEAR), dtype=np.float32) / 255.0
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    mx = x.max(2); mn = x.min(2)
    sat = (mx - mn) / (mx + 1e-5)
    gx = np.abs(np.diff(lum, axis=1)).mean()
    gy = np.abs(np.diff(lum, axis=0)).mean()
    return {
        "w": int(w), "h": int(h), "px": int(w * h), "aspect": float(w / max(h, 1)),
        "lum_mean": float(lum.mean()), "lum_std": float(lum.std()),
        "sat_mean": float(sat.mean()), "sat_std": float(sat.std()),
        "rg_mean": float((r - g).mean()), "yb_mean": float(((r + g) * 0.5 - b).mean()),
        "grad": float(0.5 * (gx + gy)),
        "dark_frac": float((lum < 0.1).mean()), "bright_frac": float((lum > 0.9).mean()),
        "mean_r": float(r.mean()), "mean_g": float(g.mean()), "mean_b": float(b.mean()),
    }


def auc_score(vals, labels):
    vals = np.asarray(vals, float); labels = np.asarray(labels, bool)
    pos, neg = vals[labels], vals[~labels]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # rank-based AUC with ties
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order)); ranks[order] = np.arange(1, len(order) + 1)
    rpos = ranks[:len(pos)].mean()
    return float((rpos - (len(pos) + 1) / 2) / len(neg))


def spearman(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 5:
        return float("nan")
    rx = np.argsort(np.argsort(x[ok])).astype(float)
    ry = np.argsort(np.argsort(y[ok])).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


def main():
    z6 = np.load(PHYS / "d6_nores.npz", allow_pickle=True)
    z7 = np.load(PHYS / "d7_metric_full.npz", allow_pickle=True)
    names = [str(n) for n in z7["names"]]
    grp = z7["groups"].astype(str)
    pdom = z6["pdom"].astype(float)
    assert np.array_equal(z6["names"], z7["names"])
    N = len(names)

    base = {m: z7[f"base_{m}"] for m in ("psnr", "ssim", "lpips", "edge_psnr", "grad_sim", "uiqm", "uciqe")}
    tau = {m: z7[f"tau_{m}"] for m in base}
    delta = {m: tau[m] - base[m] for m in base}
    g8_delta = z7["g8_psnr"] - base["psnr"]
    ungated_psnr = z6["ens5_ungated_psnr"]
    ungated_delta = ungated_psnr - base["psnr"]

    print("computing image stats ...", flush=True)
    stats_in = []; stats_tg = []
    for i, nm in enumerate(names):
        stats_in.append(image_stats(DATA / "input" / nm))
        stats_tg.append(image_stats(DATA / "target" / nm))
        if (i + 1) % 300 == 0:
            print(f"  {i+1}/{N}", flush=True)
    keys = list(stats_in[0].keys())
    for k in keys:
        arr = np.array([s[k] for s in stats_in], float)
        for j, n in enumerate(names):
            pass
    # build table as list of dicts
    rows = []
    for i, nm in enumerate(names):
        r = {"idx": i, "name": nm, "group": grp[i], "subtype": nm.split("__")[0],
             "pdom": float(pdom[i]), "gate_open": bool(pdom[i] >= 0.8)}
        for m in base:
            r[f"base_{m}"] = float(base[m][i])
            r[f"tau_{m}"] = float(tau[m][i])
            r[f"d_{m}"] = float(delta[m][i])
        r["ungated_psnr"] = float(ungated_psnr[i])
        r["d_ungated_psnr"] = float(ungated_delta[i])
        r["d_g8_psnr"] = float(g8_delta[i])
        for k in keys:
            r[f"in_{k}"] = float(stats_in[i][k])
            r[f"tg_{k}"] = float(stats_tg[i][k])
        rows.append(r)

    # ---------------- EUVP false positives ----------------
    euvp_idx = np.where(grp == "euvp")[0]
    fp_mask_e = pdom[euvp_idx] > 0.5
    fp_idx = euvp_idx[fp_mask_e]
    fp_sorted = fp_idx[np.argsort(-pdom[fp_idx])]
    print(f"EUVP n={len(euvp_idx)} FP(>0.5)={len(fp_idx)} FP(>=0.8)={(pdom[euvp_idx]>=0.8).sum()}")

    def summarize(ids):
        out = {"n": int(len(ids))}
        for m in base:
            out[f"base_{m}"] = float(np.nanmean(base[m][ids]))
            out[f"d_{m}"] = float(np.nanmean(delta[m][ids]))
        out["d_psnr_ungated"] = float(np.nanmean(ungated_delta[ids]))
        out["pdom_mean"] = float(pdom[ids].mean())
        return out

    fp_set = set(fp_sorted.tolist())
    nonfp_e = [int(i) for i in euvp_idx if i not in fp_set]
    uieb_idx = np.where(grp == "uieb")[0]
    coral_idx = np.where(grp == "coral")[0]

    # feature AUC: distinguish FP EUVP from other EUVP
    labels_fp = np.array([i in fp_set for i in range(N)])
    feat_names = [f"in_{k}" for k in keys] + [f"tg_{k}" for k in keys] + \
                 ["pdom", "base_psnr", "base_ssim", "base_lpips", "base_uiqm"]
    auc_euvp_fp = {}
    for f in feat_names:
        vals = np.array([r[f] for r in rows])
        auc_euvp_fp[f] = auc_score(vals[euvp_idx], labels_fp[euvp_idx])

    # resolution / subtype breakdown
    from collections import Counter
    def res_key(ids):
        return Counter((rows[i]["in_w"], rows[i]["in_h"]) for i in ids)

    # check exact file duplicates via bytes hash
    import hashlib
    md5 = {}
    for i, nm in enumerate(names):
        b = hashlib.md5((DATA / "input" / nm).read_bytes()).hexdigest()
        md5.setdefault(b, []).append(nm)
    dup_groups = [v for v in md5.values() if len(v) > 1]
    fp_dup = [d for d in dup_groups if any(x in {names[i] for i in fp_set} for x in d)]

    # thumbnail similarity: for FP find nearest non-EUVP test image
    def thumb(path, s=32):
        im = Image.open(path).convert("RGB").resize((s, s), Image.BILINEAR)
        a = np.asarray(im, dtype=np.float32) / 255.0
        a = a - a.mean()
        return a.reshape(-1) / (np.linalg.norm(a) + 1e-8)
    th = {}
    # compute thumbs only for EUVP FP + all non-EUVP + 100 random EUVP
    sel = sorted(set(fp_sorted.tolist()) | set(uieb_idx.tolist()) | set(coral_idx.tolist()))
    for i in sel:
        th[i] = thumb(DATA / "input" / names[i])
    nn_rows = []
    for i in fp_sorted:
        best = (-2, -1)
        for j in sel:
            if j == i:
                continue
            sim = float(th[i] @ th[j])
            if sim > best[0]:
                best = (sim, j)
        nn_rows.append({"name": names[i], "pdom": float(pdom[i]),
                        "nearest_name": names[best[1]], "nearest_group": grp[best[1]],
                        "nearest_sim": best[0]})

    # ---------------- UIEB reliability ----------------
    # gate opens for pdom>=0.8; report delta on opened/closed UIEB
    uie = uieb_idx
    u_open = uie[pdom[uie] >= 0.8]
    u_closed = uie[pdom[uie] < 0.8]
    uieb_summary = {
        "n": len(uie), "open_frac": float(len(u_open) / len(uie)),
        "open_delta_psnr": float(delta["psnr"][u_open].mean()) if len(u_open) else None,
        "closed_delta_psnr": float(delta["psnr"][u_closed].mean()) if len(u_closed) else None,
        "neg_frac": float((delta["psnr"][uie] < 0).mean()),
        "oracle_max_delta": float(np.maximum(delta["psnr"][uie], 0).mean()),
        "tau_delta": float(delta["psnr"][uie].mean()),
        "oracle_gain_over_tau": float((np.maximum(delta["psnr"][uie], 0) - delta["psnr"][uie]).mean()),
        "pdom_quantiles": [float(x) for x in np.quantile(pdom[uie], [0, .05, .25, .5, .75, .95, 1])],
    }
    # correlations on UIEB and on all: which input stats predict delta_tau and delta of opening?
    corr = {}
    for f in feat_names:
        vals = np.array([r[f] for r in rows])
        corr[f] = {"uieb_spearman": spearman(vals[uie], delta["psnr"][uie]),
                   "euvp_spearman": spearman(vals[euvp_idx], ungated_delta[euvp_idx]),
                   "all_spearman": spearman(vals, delta["psnr"])}

    # oracle bounds from tau gating on all
    tau_p = tau["psnr"]
    oracle_img = base["psnr"] + np.maximum(delta["psnr"], 0)
    close_euvp = tau_p.copy(); close_euvp[euvp_idx] = base["psnr"][euvp_idx]

    # simple threshold scans of input stats for EUVP FP (descriptive; not fitted)
    # find stats where FP stand out; print top AUCs
    auc_sorted = sorted(auc_euvp_fp.items(), key=lambda x: -abs(x[1] - 0.5))

    report = {
        "n_test": N,
        "baseline_psnr": float(base["psnr"].mean()),
        "ens5_tau_psnr": float(tau["psnr"].mean()),
        "oracle_close_euvp_psnr": float(close_euvp.mean()),
        "oracle_per_image_psnr": float(oracle_img.mean()),
        "euvp": {
            "n": len(euvp_idx),
            "fp_gt_0.5": summarize(fp_sorted),
            "fp_ge_0.8": summarize(euvp_idx[pdom[euvp_idx] >= 0.8]),
            "nonfp": summarize(nonfp_e),
            "all": summarize(euvp_idx),
            "fp_subtypes": dict(Counter(rows[i]["subtype"] for i in fp_sorted)),
            "all_subtypes": dict(Counter(rows[i]["subtype"] for i in euvp_idx)),
            "fp_resolutions": {f"{k[0]}x{k[1]}": v for k, v in res_key(fp_sorted).items()},
            "all_resolutions_top": {f"{k[0]}x{k[1]}": v for k, v in res_key(euvp_idx).most_common(12)},
            "auc_fp_vs_euvp": auc_euvp_fp,
            "auc_sorted_abs": auc_sorted[:15],
            "dup_groups_with_fp": fp_dup,
            "fp_list": [rows[i] for i in fp_sorted],
            "fp_nn": nn_rows,
        },
        "uieb": uieb_summary,
        "correlations": corr,
        "fp_total_loss": {
            "sum_d_psnr_ungated": float(ungated_delta[fp_sorted].sum()),
            "sum_d_psnr_tau": float(delta["psnr"][fp_sorted].sum()),
            "mean_d_psnr_ungated": float(ungated_delta[fp_sorted].mean()),
            "mean_d_psnr_tau": float(delta["psnr"][fp_sorted].mean()),
            "delta_pooled_if_all_closed": float(-delta["psnr"][fp_sorted].sum() / N),
        },
    }
    (PHYS / "diagnose_style_errors.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # CSV: FP detail
    fp_cols = ["name", "subtype", "pdom", "gate_open", "base_psnr", "tau_psnr", "d_psnr",
               "base_ssim", "d_ssim", "base_lpips", "d_lpips", "base_uiqm", "base_uciqe",
               "d_ungated_psnr", "d_g8_psnr", "in_w", "in_h", "in_lum_mean", "in_sat_mean",
               "in_lum_std", "in_rg_mean", "in_yb_mean", "in_grad", "tg_lum_mean", "tg_sat_mean"]
    with open(PHYS / "diagnose_style_errors_fp.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=fp_cols)
        wr.writeheader()
        for i in fp_sorted:
            r = rows[i]
            wr.writerow({k: r.get(k, "") for k in fp_cols})

    # CSV: all
    all_cols = ["name", "group", "subtype", "pdom", "gate_open"] + \
               [f"base_{m}" for m in base] + [f"d_{m}" for m in base] + \
               ["d_ungated_psnr", "d_g8_psnr"] + \
               [f"in_{k}" for k in keys] + [f"tg_{k}" for k in keys]
    with open(PHYS / "diagnose_style_errors_all.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=all_cols)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: r.get(k, "") for k in all_cols})

    # montage of top FPs (input | target | ? no y0 locally) -> input & target pairs
    top = fp_sorted[:12]
    tile = 220
    cols = 2
    rows_n = (len(top) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * 2 * tile, rows_n * tile), (30, 30, 30))
    dr = ImageDraw.Draw(canvas)
    for k, i in enumerate(top):
        inp = Image.open(DATA / "input" / names[i]).convert("RGB")
        tgt = Image.open(DATA / "target" / names[i]).convert("RGB")
        inp.thumbnail((tile, tile)); tgt.thumbnail((tile, tile))
        x0 = (k % cols) * 2 * tile; y0 = (k // cols) * tile
        canvas.paste(inp, (x0 + (tile - inp.size[0]) // 2, y0 + (tile - inp.size[1]) // 2))
        canvas.paste(tgt, (x0 + tile + (tile - tgt.size[0]) // 2, y0 + (tile - tgt.size[1]) // 2))
        dr.text((x0 + 4, y0 + 4), f"pdom={pdom[i]:.2f}", fill=(255, 80, 80))
    canvas.save(PHYS / "diagnose_fp_montage.jpg", quality=90)

    print(json.dumps({k: report[k] for k in ("euvp",)}, indent=2)[:500])
    print("saved diagnosis files under", PHYS)


if __name__ == "__main__":
    main()
