"""Render qualitative examples and the social-preview cover for P14.

Two modes:
  --from-npz <qual_dump.npz>  compose figures from tiles dumped on the HPC
                              (exact torch 2.1.2 outputs / PSNR);
  otherwise                   run P14 inference locally with checkpoints/.
Outputs:
  assets/examples/<stem>.jpg   4-panel strips (Input | NORES | P14 | GT)
  assets/qualitative_grid.jpg  combined grid
  assets/cover.png             1280x640 cover
  assets/social-preview.jpg    same cover (JPEG)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

CASES = [
    ("coral", "video__00238.jpg"),
    ("coral", "video__00604.jpg"),
    ("uieb", "uieb__440_img_.png"),
    ("uieb", "uieb__863_img_.png"),
    ("euvp", "euvp_dark__265127_00010748.jpg"),
    ("euvp", "euvp_in__n01914609_3615.jpg"),
]
COVER_CASES = [("coral", "video__00238.jpg"), ("uieb", "uieb__440_img_.png")]
TAU = 0.8

BG = (13, 21, 33)
PANEL_BG = (20, 30, 44)
FG = (236, 242, 248)
MUTED = (148, 163, 184)
ACCENT = (56, 189, 248)
GOOD = (52, 211, 153)
RESAMPLE = getattr(Image, "Resampling", Image).LANCZOS


def font(size: int, bold: bool = False):
    names = ["segoeuib.ttf", "arialbd.ttf"] if bold else ["segoeui.ttf", "arial.ttf"]
    for n in names:
        p = Path("C:/Windows/Fonts") / n
        if p.exists():
            return ImageFont.truetype(str(p), size)
    return ImageFont.load_default()


def fit_tile(arr_u8: np.ndarray, w: int, h: int) -> Image.Image:
    im = Image.fromarray(arr_u8).convert("RGB")
    scale = min(w / im.width, h / im.height)
    nw, nh = max(1, round(im.width * scale)), max(1, round(im.height * scale))
    im = im.resize((nw, nh), RESAMPLE)
    tile = Image.new("RGB", (w, h), PANEL_BG)
    tile.paste(im, ((w - nw) // 2, (h - nh) // 2))
    return tile


def draw_strip(tiles, labels, title, subtitle, delta, tw=360, th=240):
    pad = 14
    head = 64
    w = 4 * tw + 5 * pad
    h = head + 26 + th + 20
    canvas = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(canvas)
    d.text((pad, 10), title, fill=FG, font=font(22, True))
    d.text((pad + d.textlength(title, font=font(22, True)) + 16, 16), subtitle, fill=MUTED, font=font(15))
    badge = f"PSNR {delta}"
    fsmall = font(15, True)
    bw = d.textlength(badge, font=fsmall) + 20
    d.rounded_rectangle((w - pad - bw, 10, w - pad, 38), radius=14, fill=(20, 60, 50), outline=(16, 185, 129), width=1)
    d.text((w - pad - bw + 10, 15), badge, fill=GOOD, font=fsmall)
    y0 = head + 24
    for i, (im, lab) in enumerate(zip(tiles, labels)):
        x = pad + i * (tw + pad)
        d.text((x + 2, y0 - 20), lab, fill=ACCENT if i == 2 else MUTED, font=font(14, i == 2))
        canvas.paste(im, (x, y0))
    return canvas


def load_heads(device):
    import torch
    from probe_gated_style import GatedStyleHead
    from probe_style_extra import LowRankStyleHead
    ck = HERE.parent / "checkpoints"
    c42 = torch.load(ck / "d3v2_nores_heads.pt", map_location="cpu", weights_only=False)
    c123 = torch.load(ck / "d3v2_nores_s123_heads.pt", map_location="cpu", weights_only=False)
    cex = torch.load(ck / "d4_nores_extra_heads.pt", map_location="cpu", weights_only=False)
    cd5 = torch.load(ck / "d5_nores_heads.pt", map_location="cpu", weights_only=False)
    cp9 = torch.load(ck / "p9_protect_heads.pt", map_location="cpu", weights_only=False)
    xm = np.asarray(c42["xm"], dtype=np.float32)
    xs = np.asarray(c42["xs"], dtype=np.float32)
    d_in = len(xm)
    heads = {}
    hn = GatedStyleHead(d_in, hid=256, use_gate=False); hn.load_state_dict(cp9["neg"]); heads["neg"] = hn.to(device).eval()
    h1 = GatedStyleHead(d_in, hid=256, use_gate=False)
    h1.load_state_dict({k: v for k, v in c123["methods"]["mlp"].items() if k.startswith("style.")}); heads["mlp123"] = h1.to(device).eval()
    hw = GatedStyleHead(d_in, hid=512, use_gate=False); hw.load_state_dict(cex["wide"]); heads["wide"] = hw.to(device).eval()
    hp = LowRankStyleHead(d_in, cex["basis"].float(), hid=256); hp.load_state_dict(cex["pca"]); heads["pca"] = hp.to(device).eval()
    hm = GatedStyleHead(d_in, hid=256, use_gate=False); hm.load_state_dict(cd5["mse"]); heads["mse"] = hm.to(device).eval()
    return heads, xm, xs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--assets", type=Path, default=HERE.parent / "assets")
    ap.add_argument("--from-npz", type=Path, default=None)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    ex_dir = args.assets / "examples"
    ex_dir.mkdir(parents=True, exist_ok=True)
    dump = np.load(args.from_npz, allow_pickle=True) if args.from_npz else None
    if dump is not None:
        stats = {s["name"]: s for s in json.loads(str(dump["stats"]))}
    else:
        import torch
        import xbench
        from probe_gated_style import apply_style, features_and_y0
        from test_crop_compare_full import calculate_psnr
        torch.set_num_threads(args.threads)
        model, _, _, _, _ = xbench.load_model(str(HERE.parent / "checkpoints/nores_best.pt"), torch.device("cpu"))
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        heads, xm, xs = load_heads(torch.device("cpu"))
        npz = np.load(str(HERE.parent / "results/p14_fullmetrics.npz"), allow_pickle=True)
        name_to_i = {str(n): i for i, n in enumerate(npz["names"])}
        stats = None

    records, cover_panels = [], {}
    for grp, name in CASES:
        short = name.rsplit(".", 1)[0]
        if dump is not None:
            st = stats[name]
            pdom, pb, pt, pf = st["pdom"], st["psnr_base"], st["psnr_tta"], st["psnr_final"]
            tiles = [Image.fromarray(dump[f"{short}__{k}"]).convert("RGB") for k in ("in", "base", "final", "gt")]
            in_u8, fin_u8 = dump[f"{short}__in"], dump[f"{short}__final"]
        else:
            a = np.asarray(Image.open(args.data / "test/input" / name).convert("RGB"), dtype=np.float32) / 255.0
            b = np.asarray(Image.open(args.data / "test/target" / name).convert("RGB"), dtype=np.float32) / 255.0
            h, w = a.shape[:2]
            t0 = time.time()
            pdom = float(npz["pdom"][name_to_i[name]]) if name in name_to_i else 1.0
            x = xbench.to_tensor(xbench.pad_to(a)).unsqueeze(0)
            feats, y0v = features_and_y0(model, x)
            y0v = y0v.float().clamp(0, 1)
            yfv = model(x.flip(-1)).clamp(0, 1).flip(-1)
            yt = (0.5 * (y0v + yfv)).clamp(0, 1)
            if pdom >= TAU:
                z = (feats.float() - torch.tensor(xm)) / torch.tensor(xs)
                raw = torch.stack([heads[m](z)[0] for m in ("neg", "mlp123", "wide", "pca", "mse")], 0).mean(0)
                yfin = apply_style(yt, raw, None)
            else:
                yfin = yt
            gt = torch.from_numpy(b).permute(2, 0, 1)[None].float()
            pb = float(calculate_psnr(y0v[:, :, :h, :w], gt.clamp(0, 1)))
            pt = float(calculate_psnr(yt[:, :, :h, :w], gt.clamp(0, 1)))
            pf = float(calculate_psnr(yfin[:, :, :h, :w], gt.clamp(0, 1)))
            print(f"[{grp}] {name} pdom={pdom:.3f} base={pb:.2f} tta={pt:.2f} final={pf:.2f} ({time.time()-t0:.1f}s)", flush=True)

            def u8_tensor(t):
                return (t[0].permute(1, 2, 0).detach().numpy() * 255.0).clip(0, 255).astype(np.uint8)
            in_u8 = (a * 255).astype(np.uint8)
            fin_u8 = u8_tensor(yfin)
            tiles = [fit_tile(k, 360, 240) for k in (in_u8, u8_tensor(y0v), fin_u8, (b * 255).astype(np.uint8))]
        title = f"{grp.upper()}  ·  {short}"
        delta = f"{pb:.2f} -> {pf:.2f} ({pf - pb:+.2f} dB)"
        strip = draw_strip(tiles, ["Input", "NORES (frozen)", "P14 (ours)", "Ground truth"], title, f"pdom={pdom:.3f}", delta)
        strip.save(ex_dir / f"{short}.jpg", quality=92)
        records.append((grp, name, pb, pt, pf, pdom))
        if any(n == name for _, n in COVER_CASES):
            cover_panels[name] = (grp, in_u8, fin_u8, pb, pf)

    if records:
        strips = [Image.open(ex_dir / f"{n.rsplit('.', 1)[0]}.jpg") for _, n, *_ in records]
        W = min(s.width for s in strips)
        scaled = [s.resize((W, round(s.height * W / s.width)), RESAMPLE) for s in strips]
        cols = 2
        rows = (len(strips) + cols - 1) // cols
        g = Image.new("RGB", (cols * W + (cols + 1) * 6, rows * scaled[0].height + (rows + 1) * 6), BG)
        for k, s in enumerate(scaled):
            r, c = divmod(k, cols)
            g.paste(s, (6 + c * (W + 6), 6 + r * (s.height + 6)))
        g.save(args.assets / "qualitative_grid.jpg", quality=90)

    W, H = 1280, 640
    cover = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(cover)
    d.rectangle((0, 0, W, 8), fill=ACCENT)
    d.text((48, 44), "RESEARCH SNAPSHOT  ·  DEC 2026", fill=ACCENT, font=font(16, True))
    d.text((48, 78), "Underwater", fill=FG, font=font(54, True))
    d.text((48, 138), "Image Enhancement", fill=FG, font=font(54, True))
    d.text((48, 214), "Frozen NORES backbone + gated residual", fill=MUTED, font=font(21))
    d.text((48, 243), "affine style heads  (P14)", fill=MUTED, font=font(21))
    chips = [
        ("PSNR  24.14 -> 24.33 dB  (+0.19)", ACCENT),
        ("7 / 7 metrics improved on 1,352 test pairs", FG),
        ("coral +2.16 dB   UIEB +1.28 dB   EUVP -0.01 dB", MUTED),
    ]
    y = 310
    for text, col in chips:
        f = font(18, True if col != MUTED else False)
        tw = d.textlength(text, font=f)
        d.rounded_rectangle((48, y, 48 + tw + 32, y + 38), radius=10, fill=(22, 34, 50), outline=(45, 70, 100))
        d.text((64, y + 9), text, fill=col, font=f)
        y += 50
    d.text((48, 588), "github.com/lionblaze-debug/uie-nores-gated-style", fill=(100, 116, 139), font=font(14))

    x0, img_w, img_h = 604, 300, 169
    row_y = 56
    for grp, name in COVER_CASES:
        grp, in_u8, fin_u8, pb, pf = cover_panels[name]
        d.text((x0, row_y), f"{grp.upper()}   {pb:.2f} -> {pf:.2f} dB   ({pf - pb:+.2f})", fill=GOOD if pf >= pb else MUTED, font=font(17, True))
        yy = row_y + 28
        if dump is not None:
            in_u8 = dump[f"{name.rsplit('.', 1)[0]}__in"][19:221]
            fin_u8 = dump[f"{name.rsplit('.', 1)[0]}__final"][19:221]
        cover.paste(fit_tile(in_u8, img_w, img_h), (x0, yy))
        cover.paste(fit_tile(fin_u8, img_w, img_h), (x0 + img_w + 10, yy))
        d.rounded_rectangle((x0 + 6, yy + img_h - 26, x0 + 58, yy + img_h - 4), radius=5, fill=(10, 15, 25))
        d.rounded_rectangle((x0 + img_w + 16, yy + img_h - 26, x0 + img_w + 56, yy + img_h - 4), radius=5, fill=(10, 15, 25))
        d.text((x0 + 12, yy + img_h - 23), "Input", fill=(226, 232, 240), font=font(13, True))
        d.text((x0 + img_w + 23, yy + img_h - 23), "P14", fill=ACCENT, font=font(13, True))
        row_y += 28 + img_h + 26
    cover.save(args.assets / "cover.png")
    cover.save(args.assets / "social-preview.jpg", quality=92)
    print("saved", args.assets / "cover.png", args.assets / "social-preview.jpg")


if __name__ == "__main__":
    main()
