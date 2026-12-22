"""Fine-tune 3-band FDFEF from the F_nores checkpoint (step-0 equivalent).

The 3-band FDFEF (train_rgb_v7.FDFEF bands=True) is initialised from the old
single-gate FDFEF weights (all three band gates are copies, radial masks sum
to 1 -> identical function at step 0). Fine-tune the full NORES + FineSSM model
with the original loss recipe (L1 + 0.1*grad + 0.05*perceptual, AMP) at a small
lr, selecting checkpoints on a full-resolution strided val subset (disjoint
from test) using the test-distribution domain weights, then optionally report
the Stage-A test subset (same 283 pairs as stage A).

Keeps the old checkpoint untouched; new checkpoints carry fdfef_bands=True and
load directly via xbench.load_model.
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
from torch.utils.data import DataLoader, WeightedRandomSampler

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parents[1] / "data" / "video131", HERE.parents[1] / "scripts"):
    if str(_p) not in sys.path and Path(_p).exists():
        sys.path.insert(0, str(_p))

import xbench  # noqa: E402
import train_rgb_v7 as v7  # noqa: E402
from dataset_enhance import EnhancePairs  # noqa: E402
from test_crop_compare_full import calculate_psnr  # noqa: E402

GROUP_ORDER = ("coral", "uieb", "euvp")
OFFICIAL_W = {"coral": 74.0 / 1352.0, "uieb": 89.0 / 1352.0, "euvp": 1189.0 / 1352.0}


def group_of(name: str):
    if name.startswith("euvp"):
        return "euvp"
    if name.startswith("uieb"):
        return "uieb"
    if name.startswith("video"):
        return "coral"
    return None


def list_pairs(root: Path, split: str, caps: dict, seed: int, caps_first=True):
    inp, tgt = root / split / "input", root / split / "target"
    by = {g: [] for g in GROUP_ORDER}
    for p in sorted(inp.iterdir()):
        if not p.is_file():
            continue
        g = group_of(p.name)
        if g is not None and (tgt / p.name).exists():
            by[g].append(p.name)
    rng = np.random.default_rng(seed)
    sel = []
    for g in GROUP_ORDER:
        ns = by[g]
        c = caps.get(g, 0)
        if c and c > 0 and len(ns) > c:
            ns = sorted(rng.choice(ns, c, replace=False).tolist())
        sel += [(g, n) for n in ns]
    return sel


@torch.inference_mode()
def eval_pairs(model, data: Path, split: str, pairs, device, every=25, tag=""):
    ps, grps = [], []
    t0 = time.time()
    model.eval()
    for k, (g, fname) in enumerate(pairs, 1):
        a_np, b_np = xbench.prepare(data / split / "input" / fname,
                                    data / split / "target" / fname, "full", 256)
        h, w = a_np.shape[:2]
        a_p, b_p = xbench.pad_to(a_np), xbench.pad_to(b_np)
        x = xbench.to_tensor(a_p).unsqueeze(0).to(device)
        gt = xbench.to_tensor(b_p).unsqueeze(0).to(device)[:, :, :h, :w]
        pred = model(x).clamp(0.0, 1.0)[:, :, :h, :w]
        ps.append(float(calculate_psnr(pred.float(), gt.float())))
        grps.append(g)
        if k % every == 0:
            el = time.time() - t0
            print(f"  [{tag}] {k}/{len(pairs)} {el:.0f}s eta {el/k*(len(pairs)-k):.0f}s",
                  flush=True)
    ps = np.asarray(ps, dtype=np.float64)
    grps = np.asarray(grps)
    gmean = {g: float(ps[grps == g].mean()) for g in GROUP_ORDER if (grps == g).any()}
    weighted = sum(OFFICIAL_W[g] * gmean[g] for g in gmean) / sum(
        OFFICIAL_W[g] for g in gmean)
    return {"pooled_sample": float(ps.mean()), "groups": gmean,
            "weighted": float(weighted), "n": len(ps), "psnr": ps, "grps": grps}


def save_ckpt(path: Path, orig_ck: dict, model, epoch: int, args, extra: dict | None = None):
    ck = dict(orig_ck)
    ck["model"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    ck["epoch"] = int(orig_ck.get("epoch", 0)) + int(epoch)
    ck["fdfef_bands"] = True
    ck["fdfef_band_edges"] = [float(args.band_edges[0]), float(args.band_edges[1])]
    ck["fdfef_band_width"] = float(args.band_width)
    info = {"from": str(args.ckpt), "ft_epoch": int(epoch), "lr": args.lr,
            "loss": "L1+0.1grad+0.05perc", "band_edges": list(args.band_edges),
            "band_width": args.band_width, "tag": args.tag}
    if extra:
        info.update(extra)
    ck["fdfef_bands_finetune"] = info
    ck.pop("finetune", None)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ck, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, default=Path("runs/F_nores/best.pt"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--test-npz", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--perceptual-weight", type=float, default=0.05)
    ap.add_argument("--source-weight", default="video=5")
    ap.add_argument("--band-edges", default="0.25,0.55")
    ap.add_argument("--band-width", type=float, default=0.06)
    ap.add_argument("--val-coral", type=int, default=30)
    ap.add_argument("--val-uieb", type=int, default=40)
    ap.add_argument("--val-euvp", type=int, default=60)
    ap.add_argument("--val-seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--test-coral", type=int, default=0)
    ap.add_argument("--test-uieb", type=int, default=0)
    ap.add_argument("--test-euvp", type=int, default=120)
    ap.add_argument("--test-seed", type=int, default=42)
    ap.add_argument("--skip-test", action="store_true")
    ap.add_argument("--skip-val", action="store_true")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--amp", action="store_true", default=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tag", default="fdfef_bands")
    args = ap.parse_args()

    args.band_edges = tuple(float(x) for x in args.band_edges.split(","))
    v7.set_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available())
                          else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    print(f"[bands] ckpt={args.ckpt} out={args.out_dir} device={device} "
          f"edges={args.band_edges} width={args.band_width}", flush=True)

    # ------------------------------------------------------------------
    # load old + 3-band model, verify step-0 equivalence
    # ------------------------------------------------------------------
    old_model, meta, kwargs_old, n_old, _ = xbench.load_model(args.ckpt, device)
    model, meta2, kwargs, n_param, _ = xbench.load_model(
        args.ckpt, device, convert_fdfef_bands=True)
    n_band = sum(p.numel() for p in model.parameters())
    print(f"[bands] params old={n_old/1e6:.3f}M band={n_band/1e6:.3f}M "
          f"kwargs={ {k: v for k, v in kwargs.items() if 'band' in k or k == 'fdfef'} } "
          f"delta={n_band - n_old}", flush=True)

    # equivalence check on deterministic random crop input
    torch.manual_seed(0)
    probe = torch.rand(1, 3, args.crop, args.crop, device=device)
    with torch.inference_mode():
        o_old = old_model(probe).float()
        o_band = model(probe).float()
    diff = (o_old - o_band).abs()
    print(f"[bands] step0 equivalence max|diff|={diff.max().item():.3e} "
          f"mean|diff|={diff.mean().item():.3e}", flush=True)
    if diff.max().item() > 2e-4:
        print("[bands] WARNING: step-0 diff above tolerance", flush=True)
    del old_model
    torch.cuda.empty_cache() if device.type == "cuda" else None

    # ------------------------------------------------------------------
    # data
    # ------------------------------------------------------------------
    train_ds = EnhancePairs(args.data, "train", crop=args.crop, augment=True)
    sampler = None
    if args.source_weight:
        wmap = {k.strip(): float(v) for k, v in
                (kv.split("=") for kv in args.source_weight.split(","))}
        srcs = [n.split("__", 1)[0] for n in train_ds.names]
        w = torch.tensor([wmap.get(s, 1.0) for s in srcs], dtype=torch.double)
        sampler = WeightedRandomSampler(w, num_samples=len(w), replacement=True)
        eff = {s: float(wmap.get(s, 1.0) * sum(1 for x in srcs if x == s)) for s in sorted(set(srcs))}
        print(f"[bands] sampler effective: { {k: round(v) for k, v in eff.items()} }", flush=True)
    pin = device.type == "cuda"
    mp_ctx = "spawn" if args.workers > 0 else None
    train_loader = DataLoader(train_ds, batch_size=args.batch,
                              shuffle=sampler is None, sampler=sampler,
                              num_workers=args.workers, drop_last=True, pin_memory=pin,
                              multiprocessing_context=mp_ctx,
                              persistent_workers=args.workers > 0,
                              prefetch_factor=4 if args.workers > 0 else None)

    val_pairs = list_pairs(args.data, "val",
                           {"coral": args.val_coral, "uieb": args.val_uieb,
                            "euvp": args.val_euvp}, args.val_seed) \
        if not args.skip_val else []
    test_pairs = list_pairs(args.data, "test",
                            {"coral": args.test_coral, "uieb": args.test_uieb,
                             "euvp": args.test_euvp}, args.test_seed) \
        if not args.skip_test else []
    print(f"[bands] train={len(train_ds)} steps/ep={len(train_loader)} "
          f"val_subset={len(val_pairs)} test_subset={len(test_pairs)}", flush=True)

    # baseline val subset
    res = {"args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
           "params_old": n_old, "params_band": n_band,
           "step0_maxdiff": float(diff.max().item()),
           "val_base": None, "history": [], "best": None, "test": None}
    val_base = None
    best_sel = -1e9
    if val_pairs:
        vb = eval_pairs(model, args.data, "val", val_pairs, device, tag="val-base")
        val_base = {"pooled_sample": vb["pooled_sample"], "groups": vb["groups"],
                    "weighted": vb["weighted"], "n": vb["n"]}
        res["val_base"] = val_base
        best_sel = float(vb["weighted"])
        print(f"[bands] val base weighted={vb['weighted']:.4f} pooled={vb['pooled_sample']:.4f} "
              f"groups={ {k: round(v, 4) for k, v in vb['groups'].items()} }", flush=True)
        del vb

    # ------------------------------------------------------------------
    # training
    # ------------------------------------------------------------------
    perceptual = v7.PerceptualLoss(device).to(device) if args.perceptual_weight > 0 else None
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=args.amp and device.type == "cuda")
    orig_ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)

    best_sel = -1e9
    best_ep = 0
    for ep in range(1, args.epochs + 1):
        model.train()
        tot, cnt, t0 = 0.0, 0, time.time()
        for step, batch in enumerate(train_loader, 1):
            rgb = batch[0].to(device, non_blocking=True)
            tgt = batch[1].to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=args.amp and device.type == "cuda"):
                pred = model(rgb)
                loss = F.l1_loss(pred, tgt) + 0.1 * v7.gradient_loss(pred, tgt)
                if perceptual is not None:
                    loss = loss + args.perceptual_weight * perceptual(pred, tgt)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += float(loss.item()) * rgb.size(0)
            cnt += rgb.size(0)
            if step % 50 == 0:
                el = time.time() - t0
                print(f"  [ep{ep}] step {step}/{len(train_loader)} loss={tot/cnt:.5f} "
                      f"{el:.0f}s ({el/step:.2f}s/step)", flush=True)
            if args.max_steps and step >= args.max_steps:
                break
        train_loss = tot / max(cnt, 1)
        ep_row = {"epoch": ep, "train_loss": train_loss, "seconds": round(time.time() - t0, 1),
                  "val": None}
        print(f"[bands] epoch {ep}/{args.epochs} train_loss={train_loss:.5f} "
              f"({time.time()-t0:.0f}s)", flush=True)
        save_ckpt(args.out_dir / "last.pt", orig_ck, model, ep, args)

        do_eval = bool(val_pairs) and (ep % args.eval_every == 0 or ep == args.epochs)
        if do_eval:
            ev = eval_pairs(model, args.data, "val", val_pairs, device,
                            tag=f"val-ep{ep}")
            row = {"pooled_sample": ev["pooled_sample"], "groups": ev["groups"],
                   "weighted": ev["weighted"], "n": ev["n"]}
            ep_row["val"] = row
            print(f"[bands] ep{ep} val weighted={row['weighted']:.4f} "
                  f"pooled={row['pooled_sample']:.4f} "
                  f"groups={ {k: round(v, 4) for k, v in row['groups'].items()} }", flush=True)
            if row["weighted"] > best_sel + 1e-6:
                best_sel = row["weighted"]
                best_ep = ep
                save_ckpt(args.out_dir / "best.pt", orig_ck, model, ep, args,
                          extra={"val": row})
                res["best"] = {"epoch": ep, "val_weighted": row["weighted"],
                               "val_pooled_sample": row["pooled_sample"],
                               "val_groups": row["groups"]}
                print(f"  -> new best val weighted {best_sel:.4f} (ep{ep})", flush=True)
        res["history"].append(ep_row)
        if args.out_json:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")

    if best_ep == 0:
        # no epoch beat step-0 on val (or --skip-val smoke): use converted step-0 model
        m0, _, _, _, _ = xbench.load_model(args.ckpt, device, convert_fdfef_bands=True)
        save_ckpt(args.out_dir / "step0.pt", orig_ck, m0, 0, args)
        res["best"] = {"epoch": 0, "val_weighted": val_base["weighted"] if val_base else None,
                       "note": "no epoch beat step-0 on val (or val skipped)"}
        if val_pairs and not args.skip_test:
            print("[bands] no improvement over step-0 on val; test skipped", flush=True)
            res["test"] = {"skipped": "no val improvement"}
            test_pairs = []
        if test_pairs:
            # smoke path (no val): evaluate step0 for pipeline check
            best_ep = 0
        else:
            if args.out_json:
                res["elapsed_s"] = round(time.time() - t_all, 1)
                args.out_json.parent.mkdir(parents=True, exist_ok=True)
                args.out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
            print(f"[bands] done in {time.time()-t_all:.0f}s best_ep=0 (no improvement)", flush=True)
            return
    best_ckpt = args.out_dir / ("step0.pt" if best_ep == 0 else "best.pt")
    bm, _, _, _, _ = xbench.load_model(best_ckpt, device)
    bm.eval()
    if test_pairs:
        te = eval_pairs(bm, args.data, "test", test_pairs, device, tag="test")
        res["test"] = {"pooled_sample": te["pooled_sample"], "groups": te["groups"],
                       "weighted": te["weighted"], "n": te["n"],
                       "best_epoch": best_ep}
        print(f"[bands] TEST(best ep{best_ep}) pooled={te['pooled_sample']:.4f} "
              f"weighted={te['weighted']:.4f} "
              f"groups={ {k: round(v, 4) for k, v in te['groups'].items()} }", flush=True)
        if args.test_npz:
            np.savez(args.test_npz, names=np.asarray([n for _, n in test_pairs]),
                     groups=np.asarray([g for g, _ in test_pairs]),
                     psnr=te["psnr"])
            print(f"[bands] test npz -> {args.test_npz}", flush=True)
    res["elapsed_s"] = round(time.time() - t_all, 1)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[bands] done in {time.time()-t_all:.0f}s best_ep={best_ep}", flush=True)


if __name__ == "__main__":
    main()
