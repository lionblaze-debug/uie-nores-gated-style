"""Dump P14 qualitative example tiles + PSNR for make_figures.py (HPC helper).

Writes an npz containing per-case 360x240 RGB tiles for input/NORES/P14/GT and
a JSON `stats` string with per-image PSNR values.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import xbench  # noqa: E402
from probe_gated_style import GatedStyleHead, apply_style, features_and_y0  # noqa: E402
from probe_style_extra import LowRankStyleHead  # noqa: E402
from test_crop_compare_full import calculate_psnr  # noqa: E402

CASES = [
    ("coral", "video__00238.jpg"),
    ("coral", "video__00604.jpg"),
    ("uieb", "uieb__440_img_.png"),
    ("uieb", "uieb__863_img_.png"),
    ("euvp", "euvp_dark__265127_00010748.jpg"),
    ("euvp", "euvp_in__n01914609_3615.jpg"),
]


def fit_tile(arr_u8, w=360, h=240):
    im = Image.fromarray(arr_u8).convert("RGB")
    s = min(w / im.width, h / im.height)
    nw, nh = max(1, round(im.width * s)), max(1, round(im.height * s))
    im = im.resize((nw, nh), Image.LANCZOS)
    tile = Image.new("RGB", (w, h), (20, 30, 44))
    tile.paste(im, ((w - nw) // 2, (h - nh) // 2))
    return np.asarray(tile)


def to_u8(t):
    return (t[0].permute(1, 2, 0).detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--heads-dir", type=Path, required=True)
    ap.add_argument("--d6-npz", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tau", type=float, default=0.8)
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _, _, _, _ = xbench.load_model(str(args.ckpt), dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    hd = args.heads_dir
    c42 = torch.load(hd / "d3v2_nores_heads.pt", map_location="cpu", weights_only=False)
    c123 = torch.load(hd / "d3v2_nores_s123_heads.pt", map_location="cpu", weights_only=False)
    cex = torch.load(hd / "d4_nores_extra_heads.pt", map_location="cpu", weights_only=False)
    cd5 = torch.load(hd / "d5_nores_heads.pt", map_location="cpu", weights_only=False)
    cp9 = torch.load(hd / "p9_protect_heads.pt", map_location="cpu", weights_only=False)
    xm = np.asarray(c42["xm"], dtype=np.float32)
    xs = np.asarray(c42["xs"], dtype=np.float32)
    d_in = len(xm)
    heads = {}
    hn = GatedStyleHead(d_in, hid=256, use_gate=False); hn.load_state_dict(cp9["neg"]); heads["neg"] = hn.to(dev).eval()
    h1 = GatedStyleHead(d_in, hid=256, use_gate=False)
    h1.load_state_dict({k: v for k, v in c123["methods"]["mlp"].items() if k.startswith("style.")}); heads["mlp123"] = h1.to(dev).eval()
    hw = GatedStyleHead(d_in, hid=512, use_gate=False); hw.load_state_dict(cex["wide"]); heads["wide"] = hw.to(dev).eval()
    hp = LowRankStyleHead(d_in, cex["basis"].float(), hid=256); hp.load_state_dict(cex["pca"]); heads["pca"] = hp.to(dev).eval()
    hm = GatedStyleHead(d_in, hid=256, use_gate=False); hm.load_state_dict(cd5["mse"]); heads["mse"] = hm.to(dev).eval()
    z6 = np.load(args.d6_npz, allow_pickle=True)
    names6 = [str(x) for x in z6["names"]]
    pdom6 = z6["pdom"].astype(np.float32)
    out = {}
    stats = []
    xm_t = torch.tensor(xm, device=dev)
    xs_t = torch.tensor(xs, device=dev)
    with torch.inference_mode():
        for grp, name in CASES:
            a_np, b_np = xbench.prepare(args.data / "test/input" / name, args.data / "test/target" / name, "full", 256)
            h, w = a_np.shape[:2]
            x = xbench.to_tensor(xbench.pad_to(a_np)).unsqueeze(0).to(dev)
            gt = xbench.to_tensor(xbench.pad_to(b_np)).unsqueeze(0).to(dev)[:, :, :h, :w].float()
            i = names6.index(name) if name in names6 else -1
            pdom = float(pdom6[i]) if i >= 0 else 1.0
            feats, y0 = features_and_y0(model, x)
            y0 = y0.float().clamp(0, 1)
            yf = model(x.flip(-1)).clamp(0, 1).flip(-1)
            yt = (0.5 * (y0 + yf)).clamp(0, 1)
            if pdom >= args.tau:
                z = (feats.float() - xm_t) / xs_t
                raw = torch.stack([heads[m](z)[0] for m in ("neg", "mlp123", "wide", "pca", "mse")], 0).mean(0)
                yfin = apply_style(yt, raw, None)
            else:
                yfin = yt
            pb = float(calculate_psnr(y0[:, :, :h, :w], gt.clamp(0, 1)))
            pt = float(calculate_psnr(yt[:, :, :h, :w], gt.clamp(0, 1)))
            pf = float(calculate_psnr(yfin[:, :, :h, :w], gt.clamp(0, 1)))
            short = name.rsplit(".", 1)[0]
            out[f"{short}__in"] = fit_tile((a_np * 255).clip(0, 255).astype(np.uint8))
            out[f"{short}__base"] = fit_tile(to_u8(y0))
            out[f"{short}__final"] = fit_tile(to_u8(yfin))
            out[f"{short}__gt"] = fit_tile((b_np * 255).clip(0, 255).astype(np.uint8))
            stats.append({"group": grp, "name": name, "short": short, "pdom": pdom, "psnr_base": pb, "psnr_tta": pt, "psnr_final": pf})
            print(f"[dump] {grp} {name} pdom={pdom:.3f} base={pb:.2f} tta={pt:.2f} final={pf:.2f}", flush=True)
    out["stats"] = np.array(json.dumps(stats))
    np.savez_compressed(args.out, **out)
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
