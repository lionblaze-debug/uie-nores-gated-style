"""Stage A main-framework diagnostics (read-only; no retraining).

Three questions before touching RGBEnhancerV7:
  1. FDFEF / SimpleSSM zero ablation at inference time (residual branches are
     additive: FDFEF returns x + fused, SimpleSSM returns x + y; ablating = return x).
     Evaluated on a stratified test subset, both full-image (official protocol)
     and 256 center-crop protocol, for runs/F_nores/best.pt.
  2. Residual saturation stats of the RGBEnhancerV7 residual head
     delta = 0.2 * tanh(net.out(x)), y_pre = rgb + delta, clamp(0,1),
     measured at full resolution by domain.
  3. Proper model-error band split: E = y0(final NORES output, i.e. base +
     FineSSM colour matrix) - GT, low- vs high-frequency energy (Gaussian sigma
     4/8/16), global bias energy, luma/chroma split. This replaces the earlier
     GT-input proxy which measures the target, not the model error.

Outputs JSON summary + NPZ with per-image PSNR arrays for all conditions.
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
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import xbench  # noqa: E402
import train_rgb_v7 as tv7  # noqa: E402
from test_crop_compare_full import calculate_psnr  # noqa: E402

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

# ---------------------------------------------------------------------------
# Ablation switches (class-level, works for both plain RGBEnhancerV7 and
# FineSSMLite wrapping it because model.net is an RGBEnhancerV7 instance)
# ---------------------------------------------------------------------------
_ABLATE = {"fdfef": False, "ssm": False}
_ORIG_FDFEF_FWD = tv7.FDFEF.forward
_ORIG_SSM_FWD = tv7.SimpleSSM.forward


def _fdfef_forward(self, x):
    if _ABLATE["fdfef"]:
        return x
    return _ORIG_FDFEF_FWD(self, x)


def _ssm_forward(self, x):
    if _ABLATE["ssm"]:
        return x
    return _ORIG_SSM_FWD(self, x)


tv7.FDFEF.forward = _fdfef_forward
tv7.SimpleSSM.forward = _ssm_forward

CONDS = [
    ("base", False, False),
    ("fdfef_off", True, False),
    ("ssm_off", False, True),
    ("both_off", True, True),
]
GROUP_ORDER = ("coral", "uieb", "euvp")


def select_subset(root: Path, args):
    by = {g: [] for g in GROUP_ORDER}
    for p in sorted((root / "input").iterdir()):
        if not p.is_file():
            continue
        n = p.name
        g = ("euvp" if n.startswith("euvp") else
             "uieb" if n.startswith("uieb") else
             "coral" if n.startswith("video") else None)
        if g is not None and (root / "target" / n).exists():
            by[g].append(n)
    rng = np.random.default_rng(args.seed)
    caps = {"coral": args.coral, "uieb": args.uieb, "euvp": args.euvp}
    sel = []
    for g in GROUP_ORDER:
        ns = by[g]
        cap = caps[g]
        if cap and cap > 0 and len(ns) > cap:
            ns = sorted(rng.choice(ns, cap, replace=False).tolist())
        sel += [(g, n) for n in ns]
    return sel


def band_split(pred_np: np.ndarray, gt_np: np.ndarray) -> dict:
    """E = pred - GT on valid (unpadded) full-res image; energies are pixel means."""
    E = (pred_np - gt_np).astype(np.float32)
    mse = float(np.mean(E * E))
    bias = E.reshape(-1, 3).mean(0)
    bias_e = float(np.mean(bias * bias))
    out = {"mse": mse, "bias_energy": bias_e,
           "bias_rgb": bias.tolist()}
    if cv2 is None:
        return out
    for s in (4, 8, 16):
        low = np.stack([cv2.GaussianBlur(E[..., c], (0, 0), s)
                        for c in range(3)], axis=-1)
        low_e = float(np.mean(low * low))
        high = E - low
        high_e = float(np.mean(high * high))
        out[f"low{s}"] = low_e
        out[f"high{s}"] = high_e
    low8 = np.stack([cv2.GaussianBlur(E[..., c], (0, 0), 8)
                     for c in range(3)], axis=-1)
    lum = E.mean(2)
    low_lum = low8.mean(2)
    chroma = E - lum[..., None]
    low_chroma = low8 - low_lum[..., None]
    out["luma_e"] = float(np.mean(lum * lum))
    out["chroma_e"] = float(np.mean(chroma * chroma))
    out["luma_low8"] = float(np.mean(low_lum * low_lum))
    out["chroma_low8"] = float(np.mean(low_chroma * low_chroma))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True,
                    help="enhance_dataset root with test/{input,target}")
    ap.add_argument("--ckpt", type=Path, default=Path("runs/F_nores/best.pt"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--npz", type=Path, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--coral", type=int, default=0, help="0 = all")
    ap.add_argument("--uieb", type=int, default=0, help="0 = all")
    ap.add_argument("--euvp", type=int, default=120, help="0 = all")
    ap.add_argument("--protocols", default="full,crop")
    ap.add_argument("--crop", type=int, default=256)
    args = ap.parse_args()

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available())
                          else "cpu")
    protocols = [p.strip() for p in args.protocols.split(",") if p.strip()]
    root = args.data / "test"
    sel = select_subset(root, args)
    counts = {g: sum(1 for gg, _ in sel if gg == g) for g in GROUP_ORDER}
    print(f"[stageA] subset={len(sel)} {counts} protocols={protocols} device={device}",
          flush=True)

    model, meta, kwargs, n_param, domains = xbench.load_model(args.ckpt, device)
    model.eval()
    print(f"[stageA] ckpt={args.ckpt} params={n_param/1e6:.3f}M film={meta.get('film_mode')}",
          flush=True)

    # capture raw logits of the residual output conv (delta = 0.2*tanh(raw))
    cap = {"raw": None}

    def _out_hook(_m, _inp, out):
        cap["raw"] = out.detach()

    handle = model.net.out.register_forward_hook(_out_hook)

    names = [n for _, n in sel]
    groups = [g for g, _ in sel]
    arr = {}   # (protocol, cond) -> list[float]
    band_rows = []
    sat_rows = []
    t_all = time.time()

    for proto in protocols:
        for cond, off_f, off_s in CONDS:
            _ABLATE["fdfef"] = off_f
            _ABLATE["ssm"] = off_s
            t0 = time.time()
            psnrs = []
            for k, (g, fname) in enumerate(sel, 1):
                a_np, b_np = xbench.prepare(root / "input" / fname,
                                            root / "target" / fname,
                                            proto, args.crop)
                h, w = a_np.shape[:2]
                a_p, b_p = xbench.pad_to(a_np), xbench.pad_to(b_np)
                x = xbench.to_tensor(a_p).unsqueeze(0).to(device)
                tgt = xbench.to_tensor(b_p).unsqueeze(0).to(device)[:, :, :h, :w]
                with torch.inference_mode():
                    pred = model(x).clamp(0.0, 1.0)
                pred_c = pred[:, :, :h, :w]
                p = float(calculate_psnr(pred_c, tgt))
                psnrs.append(p)

                if proto == "full" and cond == "base":
                    # ---- residual saturation stats on base residual head ----
                    if cap["raw"] is not None:
                        raw = cap["raw"].float()[:, :, :h, :w]
                        t = torch.tanh(raw)
                        at = t.abs()
                        sl = x[:, :, :h, :w]
                        delta = 0.2 * t
                        pre = sl + delta
                        inside = ((pre >= 0.0) & (pre <= 1.0)).float()
                        sat_rows.append({
                            "mean_abs_t": float(at.mean().item()),
                            "frac_gt95": float((at > 0.95).float().mean().item()),
                            "frac_gt99": float((at > 0.99).float().mean().item()),
                            "frac_delta_gt019": float((delta.abs() > 0.19).float().mean().item()),
                            "frac_pre_outside01": float(1.0 - inside.mean().item()),
                            "npix": int(h * w * 3),
                        })
                    # ---- error band split y0 - GT ----
                    pred_np = pred_c[0].permute(1, 2, 0).cpu().numpy()
                    row = band_split(pred_np, b_np)
                    row["name"] = fname
                    row["group"] = g
                    row["npix"] = int(h * w * 3)
                    band_rows.append(row)
                if k % 40 == 0:
                    print(f"  [{proto}/{cond}] {k}/{len(sel)} {time.time()-t0:.0f}s",
                          flush=True)
            arr[(proto, cond)] = np.asarray(psnrs, dtype=np.float64)
            gm = {g: float(np.mean(arr[(proto, cond)][np.asarray(groups) == g]))
                  for g in GROUP_ORDER}
            print(f"[stageA] {proto:5s} {cond:10s} pooled={float(np.mean(psnrs)):.4f} "
                  f"groups={ {g: round(v, 4) for g, v in gm.items()} } "
                  f"({time.time()-t0:.1f}s)", flush=True)
    handle.remove()

    # ------------------------------------------------------------------
    # summaries
    # ------------------------------------------------------------------
    grp_np = np.asarray(groups)
    result = {
        "config": {"ckpt": str(args.ckpt), "n_params": n_param,
                   "film_mode": meta.get("film_mode"),
                   "seed": args.seed, "protocols": protocols, "crop": args.crop,
                   "device": str(device)},
        "subset": {"total": len(sel), **counts},
        "protocols": {},
        "residual_saturation_full": {},
        "error_band_split_full": {},
    }
    for proto in protocols:
        p_out = {}
        base_arr = arr[(proto, "base")]
        for cond, _, _ in CONDS:
            v = arr[(proto, cond)]
            p_out[cond] = {
                "pooled": float(v.mean()),
                "groups": {g: float(v[grp_np == g].mean()) for g in GROUP_ORDER},
            }
        p_out["delta_vs_base"] = {
            cond: {
                "pooled": float(arr[(proto, cond)].mean() - base_arr.mean()),
                "groups": {g: float((arr[(proto, cond)] - base_arr)[grp_np == g].mean())
                           for g in GROUP_ORDER},
            } for cond, _, _ in CONDS if cond != "base"
        }
        result["protocols"][proto] = p_out

    # residual saturation (pixel-weighted over images)
    def _agg_sat(rows):
        if not rows:
            return {}
        wsum = float(sum(r["npix"] for r in rows))
        out = {}
        for k in ("mean_abs_t", "frac_gt95", "frac_gt99",
                  "frac_delta_gt019", "frac_pre_outside01"):
            out[k] = float(sum(r[k] * r["npix"] for r in rows) / wsum)
        out["n"] = len(rows)
        return out

    result["residual_saturation_full"]["all"] = _agg_sat(sat_rows)
    for g in GROUP_ORDER:
        result["residual_saturation_full"][g] = _agg_sat(
            [r for r, gg in zip(sat_rows, groups) if gg == g])

    # error band split (image-mean fractions + energy-weighted pooled fractions)
    def _agg_band(rows):
        if not rows:
            return {}
        out = {"n": len(rows)}
        for k in ("mse", "bias_energy", "low4", "high4", "low8", "high8",
                  "low16", "high16", "luma_e", "chroma_e", "luma_low8",
                  "chroma_low8"):
            out[k] = float(np.mean([r[k] for r in rows]))
        out["bias_frac_of_mse"] = out["bias_energy"] / max(out["mse"], 1e-12)
        out["lf_frac_s8"] = out["low8"] / max(out["mse"], 1e-12)
        out["hf_frac_s8"] = out["high8"] / max(out["mse"], 1e-12)
        out["lf_frac_s4"] = out["low4"] / max(out["mse"], 1e-12)
        out["lf_frac_s16"] = out["low16"] / max(out["mse"], 1e-12)
        out["chroma_share_of_mse"] = out["chroma_e"] / max(out["mse"], 1e-12)
        out["chroma_lf_frac_s8"] = out["chroma_low8"] / max(out["chroma_e"], 1e-12)
        out["luma_lf_frac_s8"] = out["luma_low8"] / max(out["luma_e"], 1e-12)
        # energy-weighted (pooled) low-freq fraction
        tot = sum(r["mse"] * r["npix"] for r in rows)
        lf8 = sum(r["low8"] * r["npix"] for r in rows)
        out["lf_frac_s8_pooled_pixels"] = lf8 / max(tot, 1e-12)
        out["mean_error_bias_rgb_abs"] = np.mean(
            [np.abs(r["bias_rgb"]) for r in rows], axis=0).tolist()
        out["base_psnr_mean"] = float(np.mean([
            10.0 * np.log10(1.0 / max(r["mse"], 1e-12)) for r in rows]))
        return out

    result["error_band_split_full"]["all"] = _agg_band(band_rows)
    for g in GROUP_ORDER:
        result["error_band_split_full"][g] = _agg_band(
            [r for r in band_rows if r["group"] == g])

    result["elapsed_s"] = round(time.time() - t_all, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")

    if args.npz:
        save = {"names": np.asarray(names), "groups": np.asarray(groups)}
        for (proto, cond), v in arr.items():
            save[f"psnr_{proto}_{cond}"] = v
        np.savez(args.npz, **save)
    print(f"[stageA] done in {time.time()-t_all:.0f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
