#!/usr/bin/env python3
"""Diagnose why the Stage-1C nbr model loses its temporal edge.

Loads saved Stage-1C (base32/64ep) and Stage-2A (base24/32ep) checkpoints and
evaluates neighbor-channel ablations at inference:
  active : y0 + raw + warped prev/next raw + masks (normal)
  zero   : neighbor channels zeroed (center-only input, but nbr weights)
  shuf   : neighbor channels taken from a random different-video triplet
  swap   : prev/next swapped
Metrics: full-res PSNR on test (474), val (474), train subset (158, every 8th),
and mean |pred_active - pred_zero| (output sensitivity to neighbor channels).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_uvmulti_temporal_spatial import SpatialHead, DataPack, psnr_array  # noqa: E402


def build_batch(pack: DataPack, idxs, mode: str):
    B = len(idxs)
    H, W = pack.H, pack.W
    x = np.empty((B, 14, H, W), dtype=np.float32)
    y0b = np.empty((B, 3, H, W), dtype=np.float32)
    gtb = np.empty((B, 3, H, W), dtype=np.float32)
    inv = 1.0 / 255.0
    for b, i in enumerate(idxs):
        i = int(i)
        y0 = pack.y0[i]
        rc = pack.center_raw[i]
        if mode == "zero":
            pr = nr = np.zeros_like(rc)
            mp = mn = np.zeros((H, W), dtype=np.uint8)
        elif mode == "active":
            pr, nr = pack.prev_raw[i], pack.next_raw[i]
            mp, mn = pack.mask_prev[i], pack.mask_next[i]
        elif mode == "shuf":
            j = int(pack.shuf[i])
            pr, nr = pack.prev_raw[j], pack.next_raw[j]
            mp, mn = pack.mask_prev[j], pack.mask_next[j]
        elif mode == "swap":
            pr, nr = pack.next_raw[i], pack.prev_raw[i]
            mp, mn = pack.mask_next[i], pack.mask_prev[i]
        else:
            raise ValueError(mode)
        x[b, 0:3] = y0 * inv
        x[b, 3:6] = rc * inv
        x[b, 6:9] = pr * inv
        x[b, 9:12] = nr * inv
        x[b, 12] = mp.astype(np.float32) * inv
        x[b, 13] = mn.astype(np.float32) * inv
        y0b[b] = y0 * inv
        gtb[b] = pack.gt[i] * inv
    return x, gtb, y0b


@torch.inference_mode()
def eval_modes(model, pack: DataPack, idxs, modes, device, batch: int = 2):
    model.eval()
    n = len(idxs)
    out = {m: np.zeros(n, dtype=np.float64) for m in modes}
    diff_sum = 0.0
    diff_n = 0
    diff_pair = ("active", "zero") if "active" in modes and "zero" in modes else None
    for s in range(0, n, batch):
        sel = idxs[s:s + batch]
        preds = {}
        for m in modes:
            x, gt, y0 = build_batch(pack, sel, m)
            xt = torch.from_numpy(x).to(device)
            y0t = torch.from_numpy(y0).to(device)
            pred = (y0t + model(xt)).clamp(0.0, 1.0).float().cpu().numpy()
            out[m][s:s + len(sel)] = psnr_array(pred, gt)
            if diff_pair is not None:
                preds[m] = pred
        if diff_pair is not None:
            d = np.abs(preds[diff_pair[0]] - preds[diff_pair[1]])
            diff_sum += float(d.mean()) * len(sel)
            diff_n += len(sel)
    res = {m: out[m] for m in modes}
    if diff_pair is not None:
        res["sens_active_zero"] = diff_sum / max(diff_n, 1)
    return res


def load_ckpt(path: Path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["state_dict"]
    base = int(sd["e1.block.0.weight"].shape[0])
    model = SpatialHead(in_ch=14, base=base).to(device)
    model.load_state_dict(sd)
    model.eval()
    return model, ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aligned", type=Path,
                    default=Path("/project/liuziang/ARC-Depth/phys_head/results_E/uvmulti_stage1b/aligned"))
    ap.add_argument("--stage1a-cache", type=Path,
                    default=Path("/project/liuziang/ARC-Depth/phys_head/results_E/uvmulti_stage1a/cache"))
    ap.add_argument("--stage1c-ckpt", type=Path,
                    default=Path("/project/liuziang/ARC-Depth/phys_head/results_E/uvmulti_stage1c/ckpt"))
    ap.add_argument("--stage2a-ckpt", type=Path,
                    default=Path("/project/liuziang/ARC-Depth/phys_head/results_E/uvmulti_stage2a/ckpt"))
    ap.add_argument("--out", type=Path,
                    default=Path("/project/liuziang/ARC-Depth/phys_head/results_E/uvmulti_diag/neighbor_ablation.json"))
    ap.add_argument("--extra", action="append", default=[],
                    help="extra nbr ckpt dirs as name:path (seeds 42,43,44; nbr_s{seed}.pt)")
    ap.add_argument("--only-extra", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    sys_args = argparse.Namespace(heads="center,nbr", stage1a_cache=args.stage1a_cache, h=720, w=1280)
    triplets = json.loads((args.aligned / "triplets.json").read_text())
    pack = DataPack(sys_args, triplets, args.aligned)
    tr = pack.split_indices["train"][::8]  # 158, spans all 8 train videos
    va = pack.split_indices["val"]
    te = pack.split_indices["test"]
    print(f"[diag] train_sub={len(tr)} val={len(va)} test={len(te)}", flush=True)

    results = {"splits": {"train_sub": len(tr), "val": len(va), "test": len(te)},
               "stage1c": {}, "stage2a": {}}
    t0 = time.time()

    # Stage 1C: center models + nbr models with ablations
    for seed in ([] if args.only_extra else [42, 43, 44]):
        cp = args.stage1c_ckpt / f"center_s{seed}.pt"
        if cp.exists():
            model, _ = load_ckpt(cp, device)
            r = {}
            for sp, idx in [("train_sub", tr), ("val", va), ("test", te)]:
                rr = eval_modes(model, pack, idx, ["zero"], device)
                r[sp] = {"psnr": float(rr["zero"].mean())}
            results["stage1c"][f"center_s{seed}"] = r
            print(f"[diag] center_s{seed} test={r['test']['psnr']:.4f} val={r['val']['psnr']:.4f} "
                  f"train={r['train_sub']['psnr']:.4f}", flush=True)
        npth = args.stage1c_ckpt / f"nbr_s{seed}.pt"
        if npth.exists():
            model, _ = load_ckpt(npth, device)
            r = {}
            for sp, idx in [("train_sub", tr), ("val", va), ("test", te)]:
                modes = ["active", "zero", "shuf", "swap"]
                rr = eval_modes(model, pack, idx, modes, device)
                r[sp] = {m: float(rr[m].mean()) for m in modes}
                if "sens_active_zero" in rr:
                    r[sp]["sens_active_zero"] = float(rr["sens_active_zero"])
            results["stage1c"][f"nbr_s{seed}"] = r
            print(f"[diag] nbr_s{seed} test active={r['test']['active']:.4f} zero={r['test']['zero']:.4f} "
                  f"shuf={r['test']['shuf']:.4f} swap={r['test']['swap']:.4f} "
                  f"sens={r['test']['sens_active_zero']:.5f} | val active={r['val']['active']:.4f} "
                  f"zero={r['val']['zero']:.4f} | train active={r['train_sub']['active']:.4f} "
                  f"zero={r['train_sub']['zero']:.4f}", flush=True)

    # Stage 2A: weak teacher and its center baseline
    for name, modes in ([] if args.only_extra else [("teacher_nbr_s42", ["active", "zero", "shuf", "swap"]),
                        ("center_s42", ["zero"]),
                        ("kd0.5_s42", ["zero"])]):
        p = args.stage2a_ckpt / f"{name}.pt"
        if not p.exists():
            continue
        model, ck = load_ckpt(p, device)
        r = {}
        for sp, idx in [("train_sub", tr), ("val", va), ("test", te)]:
            rr = eval_modes(model, pack, idx, modes, device)
            r[sp] = {m: float(rr[m].mean()) for m in modes}
            if "sens_active_zero" in rr:
                r[sp]["sens_active_zero"] = float(rr["sens_active_zero"])
        results["stage2a"][name] = r
        print(f"[diag] stage2a {name} test={ {m: round(r['test'][m],4) for m in modes} } "
              f"val={ {m: round(r['val'][m],4) for m in modes} } "
              f"train={ {m: round(r['train_sub'][m],4) for m in modes} }", flush=True)

    # Extra nbr checkpoint dirs (e.g. causal dropout runs)
    results["causal"] = {}
    for spec in args.extra:
        name, d = spec.split(":", 1)
        ckdir = Path(d)
        results["causal"][name] = {}
        for seed in [42, 43, 44]:
            p = ckdir / f"nbr_s{seed}.pt"
            if not p.exists():
                print(f"[diag] missing {p}", flush=True)
                continue
            model, _ = load_ckpt(p, device)
            r = {}
            for sp, idx in [("train_sub", tr), ("val", va), ("test", te)]:
                modes = ["active", "zero", "shuf", "swap"]
                rr = eval_modes(model, pack, idx, modes, device)
                r[sp] = {m: float(rr[m].mean()) for m in modes}
                r[sp]["sens_active_zero"] = float(rr["sens_active_zero"])
            results["causal"][name][f"nbr_s{seed}"] = r
            print(f"[diag] causal {name} s{seed} test active={r['test']['active']:.4f} "
                  f"zero={r['test']['zero']:.4f} shuf={r['test']['shuf']:.4f} "
                  f"swap={r['test']['swap']:.4f} sens={r['test']['sens_active_zero']:.5f} | "
                  f"val active={r['val']['active']:.4f} zero={r['val']['zero']:.4f} "
                  f"shuf={r['val']['shuf']:.4f} | train active={r['train_sub']['active']:.4f} "
                  f"zero={r['train_sub']['zero']:.4f}", flush=True)

    results["seconds"] = round(time.time() - t0, 1)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[diag] saved {args.out} ({results['seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
