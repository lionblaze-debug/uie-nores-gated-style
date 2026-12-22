"""P14: combine horizontal-flip TTA with the final style-head pipeline.

Per test image:
  feats, y0 = features_and_y0(model, x)
  y0f = model(flip(x)) flipped back
  y_tta = 0.5*(y0 + y0f)
  raw = ensemble mean of (p9_neg + mlp123 + wide + pca + mse)
  g   = 1[pdom >= 0.8]  (from d6_nores.npz)
  y_out = apply_style(y_tta, raw, g)  (g=1 residual affine, g=0 = y_tta)

Reports PSNR/SSIM for y0, y_tta, y_out and LPIPS for y_out, pooled/groups.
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
for _p in (HERE, HERE.parents[1] / "data" / "video131", HERE.parents[1] / "scripts"):
    if str(_p) not in sys.path and Path(_p).exists():
        sys.path.insert(0, str(_p))

import xbench  # noqa: E402
from probe_gated_style import GatedStyleHead, apply_style, features_and_y0  # noqa: E402
from probe_style_extra import LowRankStyleHead  # noqa: E402
from test_crop_compare_full import calculate_psnr, calculate_ssim  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--heads42", type=Path, required=True)
    ap.add_argument("--heads123", type=Path, required=True)
    ap.add_argument("--heads_extra", type=Path, required=True)
    ap.add_argument("--heads_d5", type=Path, required=True)
    ap.add_argument("--heads_p9", type=Path, required=True)
    ap.add_argument("--d6_npz", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--npz", type=Path, default=None)
    ap.add_argument("--tau", type=float, default=0.8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=20000)
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    model, meta, kwargs, n_param, _ = xbench.load_model(args.ckpt, device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    c42 = torch.load(args.heads42, map_location="cpu", weights_only=False)
    c123 = torch.load(args.heads123, map_location="cpu", weights_only=False)
    cex = torch.load(args.heads_extra, map_location="cpu", weights_only=False)
    cd5 = torch.load(args.heads_d5, map_location="cpu", weights_only=False)
    cp9 = torch.load(args.heads_p9, map_location="cpu", weights_only=False)
    xm = np.asarray(c42["xm"], dtype=np.float32); xs = np.asarray(c42["xs"], dtype=np.float32)
    d_in = int(len(xm))

    heads = {}
    hn = GatedStyleHead(d_in, hid=256, use_gate=False); hn.load_state_dict(cp9["neg"]); heads["neg"] = hn.to(device).eval()
    h123 = GatedStyleHead(d_in, hid=256, use_gate=False)
    h123.load_state_dict({k: v for k, v in c123["methods"]["mlp"].items() if k.startswith("style.")})
    heads["mlp123"] = h123.to(device).eval()
    hw = GatedStyleHead(d_in, hid=512, use_gate=False); hw.load_state_dict(cex["wide"]); heads["wide"] = hw.to(device).eval()
    hp = LowRankStyleHead(d_in, cex["basis"].float(), hid=256); hp.load_state_dict(cex["pca"]); heads["pca"] = hp.to(device).eval()
    hm = GatedStyleHead(d_in, hid=256, use_gate=False); hm.load_state_dict(cd5["mse"]); heads["mse"] = hm.to(device).eval()
    members = ["neg", "mlp123", "wide", "pca", "mse"]
    xm_t = torch.tensor(xm, device=device); xs_t = torch.tensor(xs, device=device)

    import lpips
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()

    z6 = np.load(args.d6_npz, allow_pickle=True)
    names = [str(n) for n in z6["names"]]
    grp = z6["groups"].astype(str)
    pdom = z6["pdom"].astype(np.float32)
    N = len(names)
    if args.limit:
        N = min(N, args.limit)
    print(f"[p14] test={N} open={int((pdom[:N]>=args.tau).sum())} ({time.time()-t0:.0f}s)", flush=True)

    out = {k: {"psnr": np.zeros(N), "ssim": np.zeros(N)} for k in ("base", "tta", "final")}
    lp = np.zeros(N)
    with torch.inference_mode():
        for i, fname in enumerate(names[:N]):
            a_np, b_np = xbench.prepare(args.data / "test/input" / fname,
                                        args.data / "test/target" / fname, "full", 256)
            h, w = a_np.shape[:2]
            x = xbench.to_tensor(xbench.pad_to(a_np)).unsqueeze(0).to(device)
            gt = xbench.to_tensor(xbench.pad_to(b_np)).unsqueeze(0).to(device)[:, :, :h, :w].float()
            feats, y0 = features_and_y0(model, x)
            y0 = y0.float().clamp(0, 1)
            yf = model(x.flip(-1)).clamp(0, 1).flip(-1)
            yt = (0.5 * (y0 + yf)).clamp(0, 1)
            yt_c = yt[:, :, :h, :w].float()
            y0_c = y0[:, :, :h, :w].float()
            if pdom[i] >= args.tau:
                z = (feats.float() - xm_t) / xs_t
                raw = torch.stack([heads[m](z)[0] for m in members], 0).mean(0)
                yfin = apply_style(yt, raw, None)[:, :, :h, :w].float()
            else:
                yfin = yt_c
            out["base"]["psnr"][i] = calculate_psnr(y0_c, gt)
            out["base"]["ssim"][i] = calculate_ssim(y0_c, gt)
            out["tta"]["psnr"][i] = calculate_psnr(yt_c, gt)
            out["tta"]["ssim"][i] = calculate_ssim(yt_c, gt)
            out["final"]["psnr"][i] = calculate_psnr(yfin, gt)
            out["final"]["ssim"][i] = calculate_ssim(yfin, gt)
            lp[i] = float(lpips_fn(yfin * 2 - 1, gt * 2 - 1).item())
            if (i + 1) % 50 == 0:
                el = time.time() - t0
                print(f"  [{i+1}/{N}] {el:.0f}s eta {el/(i+1)*(N-i-1):.0f}s", flush=True)

    def boot(base, new):
        d = new - base
        rng = np.random.default_rng(0); nr = len(d); pooled = np.zeros(args.n_boot)
        for g in ("coral", "uieb", "euvp"):
            ii = np.where(grp[:N] == g)[0]
            if len(ii) == 0:
                continue
            pooled += d[ii][rng.integers(0, len(ii), size=(args.n_boot, len(ii)))].mean(1) * (len(ii) / nr)
        lo, hi = np.percentile(pooled, [2.5, 97.5])
        p = 2 * min((pooled <= 0).mean(), (pooled >= 0).mean())
        return float(d.mean()), [float(lo), float(hi)], float(p)

    res = {"tag": "p14_tta_style", "n": N, "tau": args.tau, "seconds": round(time.time() - t0, 1),
           "metrics": {}}
    for m in ("psnr", "ssim"):
        base = out["base"][m]; tta = out["tta"][m]; fin = out["final"][m]
        res["metrics"][m] = {
            "base": {"pooled": float(base.mean()), "groups": {g: float(base[grp[:N] == g].mean()) for g in ("coral", "uieb", "euvp")}},
            "tta": {"pooled": float(tta.mean()), "groups": {g: float(tta[grp[:N] == g].mean()) for g in ("coral", "uieb", "euvp")},
                    "delta": boot(base, tta)},
            "final": {"pooled": float(fin.mean()), "groups": {g: float(fin[grp[:N] == g].mean()) for g in ("coral", "uieb", "euvp")},
                      "delta": boot(base, fin), "vs_tta": boot(tta, fin)},
        }
        print(f"[p14] {m:6s} base={base.mean():.4f} tta={tta.mean():.4f} final={fin.mean():.4f} "
              f"final-base {res['metrics'][m]['final']['delta'][0]:+.4f} "
              f"final-tta {res['metrics'][m]['final']['vs_tta'][0]:+.4f} | "
              f"groups final={res['metrics'][m]['final']['groups']}", flush=True)
    # compare LPIPS to baseline? compute only final pooled; compare against known base 0.2076
    res["lpips_final_pooled"] = float(lp.mean())
    res["lpips_final_groups"] = {g: float(lp[grp[:N] == g].mean()) for g in ("coral", "uieb", "euvp")}
    print(f"[p14] lpips final pooled={lp.mean():.4f} groups={res['lpips_final_groups']}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    if args.npz:
        arrays = {"names": np.array(names[:N]), "groups": grp[:N], "pdom": pdom[:N], "lpips_final": lp}
        for k in out:
            for m in ("psnr", "ssim"):
                arrays[f"{k}_{m}"] = out[k][m]
        np.savez_compressed(args.npz, **arrays)
    print(f"[p14] saved {args.out} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
