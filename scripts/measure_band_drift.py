"""Measure per-band gate drift after the isolated 3-band FDFEF fine-tune."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

SCRIPTS = Path(__file__).resolve().parent
for p in (SCRIPTS, SCRIPTS.parents[1] / "data" / "video131"):
    if str(p) not in sys.path and p.exists():
        sys.path.insert(0, str(p))
import xbench  # noqa: E402


def main():
    base = Path(sys.argv[1])
    ft = Path(sys.argv[2])
    out = Path(sys.argv[3])
    ck0 = torch.load(base, map_location="cpu", weights_only=False)
    ck1 = torch.load(ft, map_location="cpu", weights_only=False)
    init = xbench.fdfef_state_to_bands(ck0["model"])
    cur = ck1["model"]
    groups = {}
    for k, w0 in init.items():
        parts = k.split(".")
        if not any(t in ("band_amp", "band_phase") for t in parts):
            continue
        idx = next(i for i, p in enumerate(parts) if p in ("band_amp", "band_phase"))
        tag = ".".join(parts[:idx + 1])
        b = int(parts[idx + 1])
        groups.setdefault(tag, {}).setdefault(b, []).append(
            (cur[k].float(), w0.float()))
    per = {}
    all_drift, all_spread = [], []
    for tag, bands in groups.items():
        drifts = {}
        for b, items in sorted(bands.items()):
            rels = [float((w - w0).norm() / (w0.norm() + 1e-12)) for w, w0 in items]
            drifts[str(b)] = float(np.mean(rels))
            all_drift += rels
        bs = sorted(bands)
        spreads = []
        for i in range(len(bs)):
            for j in range(i + 1, len(bs)):
                for (wi, w0i), (wj, _) in zip(bands[bs[i]], bands[bs[j]]):
                    spreads.append(float((wi - wj).norm() / (w0i.norm() + 1e-12)))
        per[tag] = {"drift": drifts, "band_spread": float(np.mean(spreads)),
                    "n_band": len(bs)}
        all_spread += spreads
    res = {"from": str(base), "ft": str(ft),
           "mean_drift": float(np.mean(all_drift)),
           "max_drift": float(np.max(all_drift)),
           "mean_spread": float(np.mean(all_spread)),
           "per_module": per}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "per_module"}, indent=2))
    for tag, s in per.items():
        print(f"{tag}: drift={ {k: round(v, 4) for k, v in s['drift'].items()} } "
              f"spread={s['band_spread']:.4f}")


if __name__ == "__main__":
    main()
