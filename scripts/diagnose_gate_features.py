"""D9 (local diagnosis): can input-appearance stats fix the residual gate errors?

Trains a 3-class logistic classifier on *input image colour/texture statistics*
(coral / UIEB / EUVP) using a subsample of the local train split, then:
  * checks whether it recognises the 22 EUVP test images that the frozen-feature
    domain classifier mislabels as non-EUVP;
  * simulates closing the gate for images it confidently calls EUVP (exact
    per-image PSNR using D7 cached arrays);
  * tests (5-fold CV on the 89 UIEB test images) whether the sign of the style
    delta is predictable from input stats + pdom + y0 no-reference metrics.
No model forwards needed; CPU only.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

from diagnose_style_errors import image_stats, auc_score

ROOT = Path("D:/RDK")
PHYS = ROOT / "experiments/results/phys"
DS = ROOT / "data/video131/enhance_dataset"
CACHE = PHYS / "train_stat_sample.npz"

FEAT_KEYS = ["lum_mean", "lum_std", "sat_mean", "sat_std", "rg_mean", "yb_mean",
             "grad", "dark_frac", "bright_frac", "mean_r", "mean_g", "mean_b"]


def parse_group(nm):
    p = nm.split("__")[0]
    if p.startswith("video"):
        return "coral"
    if p.startswith("uieb"):
        return "uieb"
    if p.startswith("euvp"):
        return "euvp"
    return "other"


def load_train_sample(per_subtype=400, seed=42):
    if CACHE.exists():
        z = np.load(CACHE, allow_pickle=True)
        return z["X"].astype(np.float32), z["y"].astype(np.int64), list(z["names"])
    rng = np.random.default_rng(seed)
    inp = DS / "train/input"
    names = sorted(p.name for p in inp.iterdir() if p.is_file())
    by_g = {"coral": [], "uieb": [], "euvp_dark": [], "euvp_in": [], "euvp_sc": [], "euvp_test": []}
    for nm in names:
        g = parse_group(nm)
        if g in ("coral", "uieb"):
            by_g[g].append(nm)
        elif g == "euvp":
            m = re.match(r"euvp_(dark|in|sc|test)", nm)
            if m:
                by_g["euvp_" + m.group(1)].append(nm)
    sel = list(by_g["coral"]) + list(by_g["uieb"])
    for k in ("euvp_dark", "euvp_in", "euvp_sc", "euvp_test"):
        arr = by_g[k]
        idx = rng.choice(len(arr), min(per_subtype, len(arr)), replace=False)
        sel += [arr[i] for i in sorted(idx)]
    print(f"train sample n={len(sel)} (coral {len(by_g['coral'])}, uieb {len(by_g['uieb'])}, euvp {len(sel)-len(by_g['coral'])-len(by_g['uieb'])})")
    X, y, keep = [], [], []
    for i, nm in enumerate(sel, 1):
        st = image_stats(inp / nm)
        X.append([st[k] for k in FEAT_KEYS])
        g = parse_group(nm)
        y.append(0 if g == "coral" else 1 if g == "uieb" else 2)
        keep.append(nm)
        if i % 500 == 0:
            print(f"  {i}/{len(sel)}", flush=True)
    X = np.array(X, dtype=np.float32); y = np.array(y, dtype=np.int64)
    np.savez_compressed(CACHE, X=X, y=y, names=np.array(keep))
    return X, y, keep


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def train_logistic(Xtr, ytr, Xte, epochs=600, lr=0.05, l2=1e-3, seed=0, hid_quad=True):
    """3-class (or binary) linear/quadratic logistic via Adam."""
    mu = Xtr.mean(0); sd = Xtr.std(0) + 1e-6
    Ztr = (Xtr - mu) / sd; Zte = (Xte - mu) / sd
    if hid_quad:
        Ztr = np.concatenate([Ztr, Ztr ** 2], 1)
        Zte = np.concatenate([Zte, Zte ** 2], 1)
    Ztr = np.concatenate([Ztr, np.ones((len(Ztr), 1), dtype=np.float32)], 1)
    Zte = np.concatenate([Zte, np.ones((len(Zte), 1), dtype=np.float32)], 1)
    d = Ztr.shape[1]; K = int(ytr.max()) + 1
    rng = np.random.default_rng(seed)
    W = np.zeros((d, K), dtype=np.float32)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    Y = np.eye(K, dtype=np.float32)[ytr]
    for ep in range(1, epochs + 1):
        p = softmax(Ztr @ W)
        g = Ztr.T @ (p - Y) / len(Ztr) + l2 * W
        mW = 0.9 * mW + 0.1 * g; vW = 0.999 * vW + 0.001 * (g * g)
        mh = mW / (1 - 0.9 ** ep); vh = vW / (1 - 0.999 ** ep)
        W -= lr * mh / (np.sqrt(vh) + 1e-8)
    return softmax(Zte @ W)


def bin_auc(scores, labels):
    return auc_score(scores, labels)


def main():
    Xtr, ytr, tr_names = load_train_sample()
    print("train sample", Xtr.shape, np.bincount(ytr))

    # test features from the saved diagnosis CSV (same image_stats keys)
    import csv
    rows = []
    with open(PHYS / "diagnose_style_errors_all.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    Xte = np.array([[float(r[f"in_{k}"]) for k in FEAT_KEYS] for r in rows], dtype=np.float32)
    names = [r["name"] for r in rows]
    grp = np.array([r["group"] for r in rows])
    pdom = np.array([float(r["pdom"]) for r in rows])
    base = np.array([float(r["base_psnr"]) for r in rows])
    tau = base + np.array([float(r["d_psnr"]) for r in rows])
    dtau = tau - base
    d_un = np.array([float(r["d_ungated_psnr"]) for r in rows])
    pE = train_logistic(Xtr, ytr, Xte, epochs=700, lr=0.03, l2=3e-3)[:, 2]
    pred = np.argmax(train_logistic(Xtr, ytr, Xte, epochs=700, lr=0.03, l2=3e-3), 1)
    yte = np.array([0 if g == "coral" else 1 if g == "uieb" else 2 for g in grp])
    acc = float((pred == yte).mean())
    print(f"stats classifier test acc={acc:.3f}; pred dist={np.bincount(pred)}")

    fp_mask = (grp == "euvp") & (pdom > 0.5)
    euvp = grp == "euvp"; non = ~euvp
    res = {
        "stats_clf_test_acc": acc,
        "auc_euvp_vs_non": bin_auc(pE, euvp),
        "auc_fp_vs_non": bin_auc(np.r_[pE[fp_mask], pE[non]],
                                 np.r_[np.ones(fp_mask.sum(), bool), np.zeros(non.sum(), bool)]),
        "pE_by_group_mean": {g: float(pE[grp == g].mean()) for g in ("coral", "uieb", "euvp")},
        "pE_fp": [{"name": names[i], "pdom": float(pdom[i]), "pE": float(pE[i]),
                   "d_ungated": float(d_un[i])} for i in np.where(fp_mask)[0]],
    }
    print("AUC Euvp-vs-non:", round(res["auc_euvp_vs_non"], 3),
          "FP-vs-non:", round(res["auc_fp_vs_non"], 3),
          "pE mean:", res["pE_by_group_mean"])

    # simulate closing gate for confident-EUVP images
    open_now = pdom >= 0.8
    sim = {}
    for t in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        new_open = open_now & ~(pE >= t)
        newp = np.where(new_open, tau, base)
        d = newp - base
        sim[str(t)] = {
            "pooled": float(newp.mean()),
            "d_psnr": float(d.mean()),
            "coral": float(d[grp == "coral"].mean()),
            "uieb": float(d[grp == "uieb"].mean()),
            "euvp": float(d[grp == "euvp"].mean()),
            "closed_total": int((open_now & ~new_open).sum()),
            "closed_fp": int((open_now & ~new_open & fp_mask).sum()),
            "closed_uieb": int((open_now & ~new_open & (grp == "uieb")).sum()),
            "closed_coral": int((open_now & ~new_open & (grp == "coral")).sum()),
        }
    res["gate_sim_close_by_pE"] = sim
    print("gate simulation (base 24.1372, current tau 24.2968):")
    for t, v in sim.items():
        print(f"  pE>={t}: pooled {v['pooled']:.4f} d={v['d_psnr']:+.4f} coral {v['coral']:+.3f} uieb {v['uieb']:+.3f} euvp {v['euvp']:+.3f} closed(fp={v['closed_fp']},uieb={v['closed_uieb']},coral={v['closed_coral']})")

    # ---------------- UIEB reliability CV ----------------
    u = np.where(grp == "uieb")[0]
    fu = np.array([[float(rows[i][f"in_{k}"]) for k in FEAT_KEYS] +
                   [pdom[i], float(rows[i]["base_uiqm"]), float(rows[i]["base_uciqe"])]
                   for i in u], dtype=np.float32)
    lab = (dtau[u] > 0).astype(np.int64)
    rng = np.random.default_rng(7)
    fold = rng.integers(0, 5, size=len(u))
    scores = np.zeros(len(u))
    for k in range(5):
        tr = fold != k; te = fold == k
        if lab[tr].sum() == 0 or lab[tr].sum() == tr.sum():
            scores[te] = lab.mean()
            continue
        pr = train_logistic(fu[tr], lab[tr], fu[te], epochs=300, lr=0.03, l2=0.05, hid_quad=True)[:, 1]
        scores[te] = pr
    res["uieb_cv"] = {"n": int(len(u)), "pos_rate": float(lab.mean()),
                      "cv_auc": bin_auc(scores, lab),
                      "cv_acc": float(((scores > 0.5) == lab).mean())}
    print("UIEB 5-fold CV sign predictability: auc=%.3f acc=%.3f (pos rate %.2f)"
          % (res["uieb_cv"]["cv_auc"], res["uieb_cv"]["cv_acc"], lab.mean()))

    (PHYS / "diagnose_gate_features.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("saved", PHYS / "diagnose_gate_features.json")


if __name__ == "__main__":
    main()
