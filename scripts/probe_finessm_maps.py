"""Inspect the spatial usage of a FineSSMLite head on a few test pairs.

Reports per-cell affine-map spatial std (does the 16x16 map actually vary?),
mean deviation from identity, bias amplitude, residual amplitude, and the PSNR
of the bare backbone output vs the FineSSM output.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parents[1] / "data" / "video131"):
    if str(_p) not in sys.path and Path(_p).exists():
        sys.path.insert(0, str(_p))


def group_of(name: str) -> str:
    prefix = name.split("__", 1)[0]
    if prefix == "video":
        return "coral"
    if prefix == "uieb":
        return "uieb"
    return "euvp"


def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    mse = (a - b).pow(2).mean().clamp_min(1e-12)
    return float(10.0 * torch.log10(1.0 / mse))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--per-group", type=int, default=24)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--crop", type=int, default=256)
    args = ap.parse_args()

    import xbench
    from train_enh_gpu import EvalPairs

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    model, meta, kwargs, npar, _ = xbench.load_model(args.ckpt, device)
    model.eval()
    if meta.get("film_mode") != "finessm":
        raise SystemExit(f"checkpoint mode is {meta.get('film_mode')}, expected finessm")

    ds = EvalPairs(args.data, args.split, size=args.crop)
    names = list(ds.base.names)
    by_group: dict[str, list[int]] = {}
    for i, n in enumerate(names):
        by_group.setdefault(group_of(n), []).append(i)

    chosen: list[tuple[str, int]] = []
    for g in ("coral", "uieb", "euvp"):
        ids = by_group.get(g, [])
        if not ids:
            continue
        k = min(args.per_group, len(ids))
        pick = np.linspace(0, len(ids) - 1, k, dtype=int)
        chosen.extend((g, ids[j]) for j in pick)

    eye = torch.eye(3, device=device).view(1, 3, 3, 1, 1)
    agg: dict[str, dict[str, float]] = {}
    last_grid = 0
    fad_gates: dict[str, list[float]] = {}

    with torch.inference_mode():
        for i, (g, idx) in enumerate(chosen):
            x, tgt = ds[idx]
            xb = x.unsqueeze(0).to(device)
            tb = tgt.unsqueeze(0).to(device)
            j = model.net(xb)
            out = model(xb)
            gate_scalar = None
            fad_spatial = None
            if getattr(model, "use_fadapter", False):
                if getattr(model, "fadapter_spatial", False):
                    fg, fdb_s = model.fadapter_spatial_bias(xb)
                    gate_scalar = float(fg.mean())
                    fad_spatial = fdb_s.float()
                    fdM = None
                    fdb = fdb_s
                else:
                    fg, fdM, fdb = model.fadapter_params(xb)
                    gate_scalar = float(fg.mean())
                fad_gates.setdefault(g, []).append(gate_scalar)
                fad_gates.setdefault("overall", []).append(gate_scalar)
            if getattr(model, "use_hybrid", False):
                G = int(model.grid)
                c_ = model.colour_feature(xb, j)
                p = model.col_head(c_).float()
                raw_m = p[:, :9].view(1, 3, 3, G, G)
                M = eye + 0.8 * torch.tanh(raw_m)
                bias = 0.3 * torch.tanh(p[:, 9:12])
                off = 4.0 * torch.tanh(p[:, 12:30].view(1, 18, G, G))
                mask = 2.0 * torch.sigmoid(p[:, 30:39].view(1, 9, G, G))
                o_std = float(off.std(dim=(2, 3)).mean())
                o_abs = float(off.abs().mean())
                m_std = float(mask.std(dim=(2, 3)).mean())
                rec = {
                    "psnr_base": psnr(j, tb),
                    "psnr_out": psnr(out, tb),
                    "m_spatial_std": float(M.std(dim=(3, 4)).mean()),
                    "m_dev": float((M - eye).abs().mean()),
                    "b_abs": float(bias.abs().mean()),
                    "b_spatial_std": float(bias.std(dim=(2, 3)).mean()) if bias.shape[-1] > 1 else 0.0,
                    "res_abs": 0.0,
                    "res_spatial_std": 0.0,
                    "dcn_offset_std": o_std,
                    "dcn_offset_abs": o_abs,
                    "dcn_mask_std": m_std,
                    "dcn_mask_dev": float((mask - 1.0).abs().mean()),
                    "grid": G,
                }
            elif getattr(model, "use_dcn", False):
                G = int(model.grid)
                p = model.col_head(model.colour_feature(xb, j)).float()
                off = 4.0 * torch.tanh(p[:, :18].view(1, 18, G, G))
                mask = 2.0 * torch.sigmoid(p[:, 18:27].view(1, 9, G, G))
                o_std = float(off.std(dim=(2, 3)).mean())
                o_abs = float(off.abs().mean())
                m_std = float(mask.std(dim=(2, 3)).mean())
                rec = {
                    "psnr_base": psnr(j, tb),
                    "psnr_out": psnr(out, tb),
                    "m_spatial_std": o_std,
                    "m_dev": o_abs,
                    "b_abs": float(mask.mean()),
                    "b_spatial_std": m_std,
                    "res_abs": 0.0,
                    "res_spatial_std": 0.0,
                    "dcn_offset_std": o_std,
                    "dcn_offset_abs": o_abs,
                    "dcn_mask_std": m_std,
                    "dcn_mask_dev": float((mask - 1.0).abs().mean()),
                    "grid": G,
                }
            else:
                M, bias, res = model.branch_params(xb, j)
                G = int(M.shape[-1])
                rec = {
                    "psnr_base": psnr(j, tb),
                    "psnr_out": psnr(out, tb),
                    "m_spatial_std": float(M.std(dim=(3, 4)).mean()),
                    "m_dev": float((M - eye).abs().mean()),
                    "b_abs": float(bias.abs().mean()),
                    "b_spatial_std": float(bias.std(dim=(2, 3)).mean()) if bias.shape[-1] > 1 else 0.0,
                    "res_abs": float(res.abs().mean()) if res is not None else 0.0,
                    "res_spatial_std": (float(res.std(dim=(2, 3)).mean()) if res is not None else 0.0),
                    "grid": G,
                }
                if getattr(model, "use_dcnres", False) and getattr(model, "last_dcn_res", None) is not None:
                    dr = model.last_dcn_res.float()
                    rec["dcnr_res_abs"] = float(dr.abs().mean())
                    rec["dcnr_res_std"] = float(dr.std(dim=(2, 3)).mean())
                    rec["dcnr_res_dev"] = float((dr / model.dcnr_scale).abs().mean())
                if getattr(model, "use_gate", False):
                    _, u_ = model._features(xb, j)
                    if u_ is not None:
                        gg = torch.sigmoid(model.deg_gate(u_).float())
                    else:
                        gg = torch.full((1, 1, G, G), 0.5, device=device)
                    rec["gate_mean"] = float(gg.mean())
                    rec["gate_std"] = float(gg.std(dim=(2, 3)).mean())
                    rec["gate_dev"] = float((gg - 0.5).abs().mean())
                if gate_scalar is not None:
                    rec["fad_gate"] = gate_scalar
                    if fad_spatial is not None:
                        rec["fad_dm_abs"] = 0.0
                        rec["fad_db_abs"] = float(fad_spatial.abs().mean())
                        rec["fad_bias_spatial_std"] = float(fad_spatial.std(dim=(2, 3)).mean())
                        rec["fad_bias_dev_from_mean"] = float(
                            (fad_spatial - fad_spatial.mean(dim=(2, 3), keepdim=True)).abs().mean())
                    else:
                        rec["fad_dm_abs"] = float(fdM.abs().mean())
                        rec["fad_db_abs"] = float(fdb.abs().mean())
            last_grid = G
            for key in ("overall", g):
                a = agg.setdefault(key, {})
                a["_n"] = a.get("_n", 0) + 1
                for k, v in rec.items():
                    if k != "grid":
                        a[k] = a.get(k, 0.0) + v
            if (i + 1) % 12 == 0:
                print(f"[probe] {i+1}/{len(chosen)}", flush=True)

    summary = {"ckpt": str(args.ckpt), "split": args.split, "crop": args.crop,
               "n_total": len(chosen), "groups": {}, "grid": last_grid}
    for key, d in agg.items():
        n = d["_n"]
        summary["groups"][key] = {k: (v / n if k != "_n" else n) for k, v in d.items()}
    if fad_gates:
        summary["fad_gate_by_group"] = {}
        for key, vals in fad_gates.items():
            v = np.asarray(vals, dtype=float)
            summary["fad_gate_by_group"][key] = {
                "n": int(v.size), "mean": float(v.mean()), "std": float(v.std()),
                "min": float(v.min()), "max": float(v.max()),
            }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
