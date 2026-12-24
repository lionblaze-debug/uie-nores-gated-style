"""Validate P14-refit-v2 domain-gate threshold (tau) on the internal val split.

Runs the exact new pipeline (staged-v2 backbone + refit heads + 5-seed gate):
for every val image, base y0, hflip TTA yt, ungated style pred and pdom.
Final(tau) = where(pdom >= tau, style_psnr, tta_psnr). Tau is selected on val
only; test arrays (results_E/p14_refit_v2.npz) are untouched.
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

import xbench  # noqa: E402
from probe_affine_ceiling import psnr_per_image  # noqa: E402
from probe_gated_style import GatedStyleHead, apply_style, features_and_y0  # noqa: E402
from probe_gated_style_full2 import DomainClf  # noqa: E402
from probe_style_extra import LowRankStyleHead  # noqa: E402

GROUPS = ("coral", "uieb", "euvp")
W = {"coral": 74.0, "uieb": 89.0, "euvp": 1189.0}
TAUS = (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.97, 0.98, 0.99, 0.995, 1.01)


def parse_group(n):
    head = n.split("__", 1)[0]
    if head.startswith("video"):
        return "coral"
    if head.startswith("uieb"):
        return "uieb"
    if head.startswith("euvp"):
        return "euvp"
    return "other"


def wmean(v, grp):
    return float(sum(w * v[grp == g].mean() for g, w in W.items()) / sum(W.values()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--heads", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--npz", type=Path, default=None)
    ap.add_argument("--tau", type=float, default=0.8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    model, _, _, n_param, _ = xbench.load_model(args.ckpt, device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    hc = torch.load(args.heads, map_location="cpu", weights_only=False)
    xm = torch.tensor(hc["xm"], dtype=torch.float32, device=device)
    xs = torch.tensor(hc["xs"], dtype=torch.float32, device=device)
    d_in = int(xm.numel())
    heads = {}
    for m in ("neg", "mlp123", "wide", "mse"):
        h = GatedStyleHead(d_in, hid=(512 if m == "wide" else 256), use_gate=False)
        h.load_state_dict(hc["heads"][m]); heads[m] = h.to(device).eval()
    hp = LowRankStyleHead(d_in, hc["basis"].float(), hid=256)
    hp.load_state_dict(hc["heads"]["pca"]); heads["pca"] = hp.to(device).eval()
    clfs = []
    for st in hc["gate"]["clfs"]:
        clf = DomainClf(d_in)
        clf.load_state_dict(st); clfs.append(clf.to(device).eval())
    print(f"[valtau] model={n_param/1e6:.3f}M heads={list(heads)} clfs={len(clfs)}", flush=True)

    val_root = args.data / "val"
    all_names = sorted(p.name for p in (val_root / "input").iterdir() if p.is_file())
    val_names = [n for n in all_names if parse_group(n) != "other"]
    if args.limit:
        val_names = val_names[:args.limit]
    N = len(val_names)
    val_groups = np.array([parse_group(n) for n in val_names])

    psnr_base = np.zeros(N); psnr_tta = np.zeros(N); psnr_style = np.zeros(N)
    pdom = np.zeros(N, dtype=np.float32)
    with torch.inference_mode():
        for i, fname in enumerate(val_names):
            a_np, b_np = xbench.prepare(val_root / "input" / fname, val_root / "target" / fname, "full", 256)
            h, w = a_np.shape[:2]
            x = xbench.to_tensor(xbench.pad_to(a_np)).unsqueeze(0).to(device)
            gt = xbench.to_tensor(xbench.pad_to(b_np)).unsqueeze(0).to(device)[:, :, :h, :w].float()
            feats, y0 = features_and_y0(model, x)
            y0 = y0.float().clamp(0, 1)[:, :, :h, :w]
            yf = model(x.flip(-1)).clamp(0, 1).flip(-1)[:, :, :h, :w].float()
            yt = (0.5 * (y0 + yf)).clamp(0, 1)
            z = (feats.float() - xm) / xs
            raw = torch.stack([heads[m](z)[0] for m in ("neg", "mlp123", "wide", "pca", "mse")], 0).mean(0)
            sty = apply_style(yt, raw, None)
            prob = None
            for clf in clfs:
                p = torch.softmax(clf(z).float(), dim=1)
                prob = p if prob is None else prob + p
            p = prob / float(len(clfs))
            pdom[i] = float((p[:, 0] + p[:, 1])[0].item())
            psnr_base[i] = float(psnr_per_image(y0, gt)[0])
            psnr_tta[i] = float(psnr_per_image(yt, gt)[0])
            psnr_style[i] = float(psnr_per_image(sty, gt)[0])
            if (i + 1) % 50 == 0 or i + 1 == N:
                el = time.time() - t0
                print(f"  [valtau] {i+1}/{N} {el:.0f}s eta {el/(i+1)*(N-i-1):.0f}s", flush=True)

    def summaries(v):
        return {"weighted": wmean(v, val_groups),
                "macro": float(np.mean([v[val_groups == g].mean() for g in GROUPS])),
                "groups": {g: float(v[val_groups == g].mean()) for g in GROUPS}}

    base_s = summaries(psnr_base); tta_s = summaries(psnr_tta); style_s = summaries(psnr_style)
    table = []
    for tau in TAUS:
        v = np.where(pdom >= tau, psnr_style, psnr_tta)
        ss = summaries(v)
        row = {"tau": tau, **ss,
               "open": int((pdom >= tau).sum()),
               "open_by_group": {g: int(((pdom >= tau) & (val_groups == g)).sum()) for g in GROUPS}}
        table.append(row)
        print(f"[valtau] tau={tau:.3f} weighted={ss['weighted']:.4f} macro={ss['macro']:.4f} "
              f"groups={ {g: round(x, 3) for g, x in ss['groups'].items()} } open={row['open']}", flush=True)

    ref08 = next(r for r in table if abs(r["tau"] - 0.8) < 1e-9)
    best_w = max(table, key=lambda r: r["weighted"])
    best_m = max(table, key=lambda r: r["macro"])
    res = {"tag": "p14_refit_v2_val_tau", "val_images": N, "seconds": round(time.time() - t0, 1),
           "base": base_s, "tta": tta_s, "style_ungated": style_s,
           "tau_ref": 0.8, "tau_ref_row": ref08,
           "best_tau_weighted": best_w["tau"], "best_tau_macro": best_m["tau"],
           "pdom_open_0.8_by_group": ref08["open_by_group"],
           "pdom_mean_by_group": {g: float(pdom[val_groups == g].mean()) for g in GROUPS},
           "tau_table": table}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[valtau] best tau weighted={best_w['tau']} macro={best_m['tau']} saved {args.out}", flush=True)
    if args.npz:
        np.savez_compressed(args.npz, names=np.array(val_names), groups=val_groups,
                            pdom=pdom, psnr_base=psnr_base, psnr_tta=psnr_tta,
                            psnr_style=psnr_style)
        print(f"[valtau] saved {args.npz}", flush=True)


if __name__ == "__main__":
    main()
