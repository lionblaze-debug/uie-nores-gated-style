"""Leakage audit for external SandBAR evaluation on our 1,352 test pairs.

Usage:
  python audit_sandbar_leak.py --npz results/stage0_sandbar.npz \
      --ours results/p14_fullmetrics.npz --train data/sandbar_splits/train.txt \
      --out results/stage0_sandbar_cleancompare.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

GROUPS = ("coral", "uieb", "euvp")
W = {"coral": 74.0, "uieb": 89.0, "euvp": 1189.0}


def sb_stem(name: str) -> str:
    stem = name.strip().rsplit(".", 1)[0].lower()
    for p in ("uieb_", "euvp_", "coral_", "lsui_"):
        if stem.startswith(p):
            stem = stem[len(p):]
    return stem


def ours_stem(name: str) -> str:
    return name.split("__", 1)[1].rsplit(".", 1)[0].lower()


def wmean(v, mask, groups):
    num = den = 0.0
    for g, w in W.items():
        m = mask & (groups == g)
        if m.any():
            num += w * float(v[m].mean())
            den += w
    return num / den


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", type=Path, required=True, help="SandBAR per-image npz")
    ap.add_argument("--ours", type=Path, required=True, help="P14 per-image npz")
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    s = np.load(args.npz, allow_pickle=True)
    d = np.load(args.ours, allow_pickle=True)
    names = [str(x) for x in s["names"]]
    groups = np.array([str(x) for x in s["groups"]])
    sb, base, final = s["psnr"], d["base_psnr"], d["final_psnr"]

    train = {sb_stem(x) for x in args.train.read_text().splitlines() if x.strip()}
    leak = np.array([ours_stem(n) in train for n in names])
    clean = ~leak

    def summary(v, m):
        return {
            "weighted": wmean(v, m, groups),
            "pooled": float(v[m].mean()),
            "groups": {g: float(v[m & (groups == g)].mean()) for g in GROUPS if (m & (groups == g)).any()},
        }

    res = {
        "leak_count": int(leak.sum()),
        "leak_by_group": {g: int((leak & (groups == g)).sum()) for g in GROUPS},
        "n_clean": int(clean.sum()),
        "all": {"sandbar": summary(sb, np.ones_like(clean)), "p14": summary(final, np.ones_like(clean))},
        "clean": {"sandbar": summary(sb, clean), "p14_base": summary(base, clean), "p14_final": summary(final, clean)},
        "clean_delta_p14_minus_sandbar": {
            k: summary(final, clean)["groups"][k] - summary(sb, clean)["groups"][k] for k in GROUPS
        },
    }
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
