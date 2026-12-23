"""Stage-1A temporal oracle on the UVMulti Stage-0 pack (frozen NORES).

Question: do adjacent frames (t-1, t+1) carry enhancement-relevant information
beyond the center frame I_t that a single-frame model cannot extract?

Protocol
- 14 clips (official UVMulti split: train 8 / val 3 / test 3), 160 frames each
  (source frames 00030-00189). Center triplets t=1..158: 1264 / 474 / 474.
- Frozen NORES (`runs/F_nores/best.pt`) gives y0 and 678-d global features
  (same features as the P14 style heads). Cache y0 uint8 + GT uint8 at
  720x1280, raw features, and GT features for all 2240 frames.
- Train small zero-init residual-affine heads on top of fixed y0:
    center : center features (678)                 -> 12-d affine
    nbr    : [center, t-1, t+1] raw features       -> 12-d affine
    rand   : [center, far random frames] features  -> shuffle-time control
    gtnbr  : [center, t-1 GT, t+1 GT] features     -> GT-neighbor oracle
  MLP hidden 128, 40 epochs, L1 on random 256 crops, 3 seeds. Best epoch by
  full-res val PSNR; report full-res val/test PSNR and per-frame test arrays.
- Global pooled features are translation-invariant, so alignment is skipped in
  this probe (spatial/flow fusion is Stage-1B).
"""
from __future__ import annotations

import argparse
import csv
import json
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

import xbench
from probe_gated_style import features_and_y0, apply_style
from test_crop_compare_full import calculate_psnr


def load_tensor(path: Path) -> torch.Tensor:
    a = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(a.transpose(2, 0, 1).copy())


def prepare_cache(args, device):
    root, cdir = args.data, args.out / "cache"
    cdir.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(root / "manifest.csv", encoding="utf-8")))
    frames = []
    for r in rows:
        sp, v = r["split"], r["video"]
        seq = sorted(p.name for p in (root / sp / v / "sequence").glob("*.jpg"))
        enh = sorted(p.name for p in (root / sp / v / "sequence_enh").glob("*.jpg"))
        assert seq == enh, f"mismatch {sp}/{v}"
        for t, fn in enumerate(seq):
            frames.append({"split": sp, "video": v, "t": t,
                           "raw": f"{sp}/{v}/sequence/{fn}",
                           "gt": f"{sp}/{v}/sequence_enh/{fn}"})
    N = len(frames)
    meta_p = cdir / "cache_meta.json"
    fraw_p, fgt_p = cdir / "feats_raw.npy", cdir / "feats_gt.npy"
    y0_p, gt_p = cdir / "y0_u8.npy", cdir / "gt_u8.npy"
    if (not args.force_cache and meta_p.exists() and fraw_p.exists() and fgt_p.exists()
            and y0_p.exists() and gt_p.exists()):
        meta = json.loads(meta_p.read_text())
        if meta.get("n") == N and meta.get("complete"):
            print(f"[s1a] cache hit n={N}", flush=True)
            return frames, meta

    model, _, _, nparam, _ = xbench.load_model(args.ckpt, device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    W, H = Image.open(root / frames[0]["raw"]).size
    assert H % 8 == 0 and W % 8 == 0
    print(f"[s1a] caching n={N} frames {H}x{W} params={nparam/1e6:.3f}M batch={args.cache_batch}", flush=True)

    y0_mm = np.lib.format.open_memmap(y0_p, mode="w+", dtype=np.uint8, shape=(N, 3, H, W))
    gt_mm = np.lib.format.open_memmap(gt_p, mode="w+", dtype=np.uint8, shape=(N, 3, H, W))
    feats_raw = None
    feats_gt = None
    base_float = np.zeros(N, dtype=np.float64)
    base_u8 = np.zeros(N, dtype=np.float64)
    t0 = time.time()
    for s in range(0, N, args.cache_batch):
        e = min(s + args.cache_batch, N)
        xr = torch.stack([load_tensor(root / frames[i]["raw"]) for i in range(s, e)]).to(device)
        xg = torch.stack([load_tensor(root / frames[i]["gt"]) for i in range(s, e)]).to(device)
        with torch.inference_mode():
            fr, y0 = features_and_y0(model, xr)
            fg, _ = features_and_y0(model, xg)
        if feats_raw is None:
            feats_raw = np.zeros((N, fr.shape[1]), dtype=np.float32)
            feats_gt = np.zeros((N, fg.shape[1]), dtype=np.float32)
        feats_raw[s:e] = fr.float().cpu().numpy()
        feats_gt[s:e] = fg.float().cpu().numpy()
        y0c = y0.float().clamp(0.0, 1.0)
        y0u8 = (y0c * 255.0).round().to(torch.uint8).cpu().numpy()
        gtu8 = (xg.float() * 255.0).round().to(torch.uint8).cpu().numpy()
        y0_mm[s:e] = y0u8
        gt_mm[s:e] = gtu8
        for j in range(e - s):
            base_float[s + j] = float(calculate_psnr(y0c[j:j + 1], xg.float()[j:j + 1]))
            base_u8[s + j] = float(calculate_psnr(
                torch.from_numpy(y0u8[j:j + 1].astype(np.float32) / 255.0),
                torch.from_numpy(gtu8[j:j + 1].astype(np.float32) / 255.0)))
        if (e % 100 == 0) or e == N:
            el = time.time() - t0
            print(f"  [cache] {e}/{N} {el:.0f}s ({el/e:.2f}s/img)", flush=True)
    np.save(fraw_p, feats_raw)
    np.save(fgt_p, feats_gt)
    y0_mm.flush(); gt_mm.flush()
    meta = {"n": N, "h": H, "w": W, "complete": True, "d_feat": int(feats_raw.shape[1]),
            "frames": frames,
            "base_psnr_float": base_float.tolist(),
            "base_psnr_u8": base_u8.tolist()}
    meta_p.write_text(json.dumps(meta), encoding="utf-8")
    print(f"[s1a] cache done {time.time()-t0:.0f}s d_feat={meta['d_feat']} "
          f"base_float={base_float.mean():.4f} max|float-u8|={np.abs(base_float-base_u8).max():.5f}",
          flush=True)
    return frames, meta


class AffineHead(nn.Module):
    def __init__(self, d_in: int, hid: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hid), nn.SiLU(inplace=True), nn.Dropout(0.1),
            nn.Linear(hid, hid // 2), nn.SiLU(inplace=True),
            nn.Linear(hid // 2, 12),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.net(x)


@torch.inference_mode()
def eval_head(head, F_norm, frame_idx, y0_mm, gt_mm, device, batch=8):
    head.eval()
    psnrs = np.zeros(len(frame_idx), dtype=np.float64)
    for s in range(0, len(frame_idx), batch):
        e = min(s + batch, len(frame_idx))
        idx = frame_idx[s:e]
        y0 = torch.from_numpy(y0_mm[idx].astype(np.float32) / 255.0).to(device)
        gt = torch.from_numpy(gt_mm[idx].astype(np.float32) / 255.0).to(device)
        pred = apply_style(y0, head(torch.from_numpy(F_norm[s:e]).to(device)), None)
        for j in range(e - s):
            psnrs[s + j] = float(calculate_psnr(pred[j:j + 1], gt[j:j + 1]))
    return psnrs


def train_one(name, Ftr, Fva, Fte, tr_c, va_c, te_c, y0_mm, gt_mm, device, args, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    mu = Ftr.mean(0); sd = Ftr.std(0) + 1e-6
    Ftr_n = ((Ftr - mu) / sd).astype(np.float32)
    Fva_n = ((Fva - mu) / sd).astype(np.float32)
    Fte_n = ((Fte - mu) / sd).astype(np.float32)
    head = AffineHead(Ftr.shape[1], args.hidden).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.wd)
    H, W = y0_mm.shape[2], y0_mm.shape[3]
    crop = args.crop
    rng = np.random.default_rng(seed)
    best = (-1e9, -1, None)
    hist = []
    n_tr = Ftr.shape[0]
    for ep in range(1, args.epochs + 1):
        head.train()
        perm = rng.permutation(n_tr)
        tot = 0.0
        for s in range(0, n_tr, args.batch):
            sel = perm[s:s + args.batch]
            ys = int(rng.integers(0, H - crop + 1))
            xs = int(rng.integers(0, W - crop + 1))
            gidx = tr_c[sel]
            y0 = np.stack([y0_mm[i, :, ys:ys + crop, xs:xs + crop] for i in gidx]).astype(np.float32) / 255.0
            gt = np.stack([gt_mm[i, :, ys:ys + crop, xs:xs + crop] for i in gidx]).astype(np.float32) / 255.0
            pred = apply_style(torch.from_numpy(y0).to(device),
                               head(torch.from_numpy(Ftr_n[sel]).to(device)), None)
            loss = F.l1_loss(pred, torch.from_numpy(gt).to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward(); opt.step()
            tot += float(loss.item()) * len(sel)
        if ep % args.eval_every == 0 or ep == args.epochs:
            pv = eval_head(head, Fva_n, va_c, y0_mm, gt_mm, device, args.eval_batch)
            vpsnr = float(pv.mean())
            hist.append({"epoch": ep, "train_l1": tot / n_tr, "val_psnr": vpsnr})
            if vpsnr > best[0]:
                best = (vpsnr, ep, {k: v.detach().cpu().clone() for k, v in head.state_dict().items()})
            print(f"  [{name} s{seed}] ep{ep} l1={tot/n_tr:.5f} val={vpsnr:.4f}", flush=True)
    head.load_state_dict(best[2]); head.eval()
    pt = eval_head(head, Fte_n, te_c, y0_mm, gt_mm, device, args.eval_batch)
    return {"name": name, "seed": seed, "best_epoch": best[1],
            "val_psnr": best[0], "test_psnr": float(pt.mean()),
            "test_psnr_arr": pt, "hist": hist}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache-batch", type=int, default=2)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--eval-batch", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--eval-every", type=int, default=4)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--heads", default="center,nbr,rand,gtnbr")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--force-cache", action="store_true")
    args = ap.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    frames, meta = prepare_cache(args, device)
    N = len(frames)
    fraw = np.load(args.out / "cache" / "feats_raw.npy")
    fgt = np.load(args.out / "cache" / "feats_gt.npy")
    y0_mm = np.load(args.out / "cache" / "y0_u8.npy", mmap_mode="r")
    gt_mm = np.load(args.out / "cache" / "gt_u8.npy", mmap_mode="r")
    lookup = {(f["split"], f["video"], f["t"]): i for i, f in enumerate(frames)}
    vids_by_split = {}
    for f in frames:
        vids_by_split.setdefault(f["split"], [])
        if f["video"] not in vids_by_split[f["split"]]:
            vids_by_split[f["split"]].append(f["video"])

    def make_trips(split):
        c, p, n, vs, ts = [], [], [], [], []
        for v in vids_by_split[split]:
            for t in range(1, 159):
                c.append(lookup[(split, v, t)])
                p.append(lookup[(split, v, t - 1)])
                n.append(lookup[(split, v, t + 1)])
                vs.append(v); ts.append(t)
        # deterministic far-frame shuffle control (same video, |dt|>=30)
        r1, r2 = [], []
        for v, t in zip(vs, ts):
            rng = np.random.default_rng(zlib.crc32(f"{split}/{v}/{t}".encode()))
            ch = [u for u in range(160) if abs(u - t) >= 30]
            rng.shuffle(ch)
            r1.append(lookup[(split, v, ch[0])]); r2.append(lookup[(split, v, ch[1])])
        return {"c": np.array(c), "p": np.array(p), "n": np.array(n),
                "v": np.array(vs), "t": np.array(ts),
                "r1": np.array(r1), "r2": np.array(r2)}
    tr, va, te = make_trips("train"), make_trips("val"), make_trips("test")

    def feat_matrix(head_name, trip):
        if head_name == "center":
            return fraw[trip["c"]].astype(np.float32)
        if head_name == "nbr":
            return np.concatenate([fraw[trip["c"]], fraw[trip["p"]], fraw[trip["n"]]], 1).astype(np.float32)
        if head_name == "rand":
            return np.concatenate([fraw[trip["c"]], fraw[trip["r1"]], fraw[trip["r2"]]], 1).astype(np.float32)
        if head_name == "gtnbr":
            return np.concatenate([fraw[trip["c"]], fgt[trip["p"]], fgt[trip["n"]]], 1).astype(np.float32)
        raise ValueError(head_name)

    base_te = np.array([meta["base_psnr_u8"][i] for i in te["c"]])
    base_va = np.array([meta["base_psnr_u8"][i] for i in va["c"]])
    base_te_float = np.array([meta["base_psnr_float"][i] for i in te["c"]])
    print(f"[s1a] triplets train/val/test={len(tr['c'])}/{len(va['c'])}/{len(te['c'])} "
          f"base val={base_va.mean():.4f} test_u8={base_te.mean():.4f} test_float={base_te_float.mean():.4f}",
          flush=True)

    results = {"tag": "uvmulti_stage1a", "n_frames": N,
               "triplets": {"train": len(tr["c"]), "val": len(va["c"]), "test": len(te["c"])},
               "base_psnr": {"val": float(base_va.mean()), "test": float(base_te.mean()),
                             "test_float": float(base_te_float.mean()),
                             "test_by_video": {v: float(base_te[te["v"] == v].mean())
                                               for v in vids_by_split["test"]}},
               "heads": {}}
    arrays = {"base_test": base_te, "test_video": te["v"], "test_t": te["t"]}
    seeds = [int(s) for s in args.seeds.split(",")]
    for head_name in [h.strip() for h in args.heads.split(",") if h.strip()]:
        Ftr = feat_matrix(head_name, tr)
        Fva = feat_matrix(head_name, va)
        Fte = feat_matrix(head_name, te)
        run = []
        for seed in seeds:
            r = train_one(head_name, Ftr, Fva, Fte, tr["c"], va["c"], te["c"],
                          y0_mm, gt_mm, device, args, seed)
            print(f"[s1a] {head_name} s{seed} best_ep={r['best_epoch']} val={r['val_psnr']:.4f} "
                  f"test={r['test_psnr']:.4f}", flush=True)
            arrays[f"{head_name}_s{seed}_test_psnr"] = r["test_psnr_arr"]
            run.append({k: v for k, v in r.items() if k != "test_psnr_arr"})
        tps = [r["test_psnr"] for r in run]
        results["heads"][head_name] = {
            "seeds": run,
            "test_psnr_mean": float(np.mean(tps)), "test_psnr_std": float(np.std(tps)),
            "test_delta_base": float(np.mean(tps) - base_te.mean()),
            "test_by_video": {v: float(np.mean([float(arrays[f"{head_name}_s{s}_test_psnr"][te["v"] == v].mean())
                                                for s in seeds]))
                              for v in vids_by_split["test"]},
        }
        print(f"[s1a] => {head_name}: test {np.mean(tps):.4f} +/- {np.std(tps):.4f} "
              f"(d_base={np.mean(tps)-base_te.mean():+.4f})", flush=True)

    # paired deltas vs center head on test (use each seed matched, then mean)
    if "center" in results["heads"]:
        base_center = np.mean([arrays[f"center_s{s}_test_psnr"] for s in seeds], 0)
        for hn, ent in results["heads"].items():
            arr = np.mean([arrays[f"{hn}_s{s}_test_psnr"] for s in seeds], 0)
            ent["test_delta_vs_center"] = float((arr - base_center).mean())

    (args.out / "stage1a_oracle.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    np.savez_compressed(args.out / "stage1a_per_frame.npz", **arrays)
    print(f"[s1a] saved {args.out/'stage1a_oracle.json'} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
