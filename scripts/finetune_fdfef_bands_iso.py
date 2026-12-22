"""Isolated fine-tune of the 108K 3-band FDFEF gates (everything else frozen).

Same 3-band FDFEF conversion as finetune_fdfef_bands.py (step-0 equivalent,
xbench.load_model(convert_fdfef_bands=True)), but ONLY the band_amp /
band_phase parameters (108,416) are trainable; the NORES backbone, SSM and
FineSSM head stay frozen.  Higher LR (2e-4) for ~6 epochs, early selection on
the full-resolution val subset (130 pairs, official domain weights).  If no
epoch beats step-0 on val, test is skipped and the run is marked failed.

Test judgement (same 283-pair Stage-A subset, same order as stagea_diag.npz):
gate_pass = delta_weighted >= +0.05 dB AND delta_euvp >= 0.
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
from finetune_fdfef_bands import (GROUP_ORDER, OFFICIAL_W, eval_pairs,  # noqa: E402
                                  list_pairs, save_ckpt)

TRAIN_KEYS = ("band_amp", "band_phase")


def band_stats(model, init):
    """Relative drift of each band copy vs the shared init, plus band spread."""
    cur = {k: v.detach().float().cpu() for k, v in model.named_parameters()
           if any(t in k for t in TRAIN_KEYS)}
    by_mod = {}
    for k, w0 in init.items():
        # key shape: net.<block>.fdfef.band_amp.<b>.<conv_idx>.<weight|bias>
        parts = k.split(".")
        idx = next((i for i, p in enumerate(parts) if p in TRAIN_KEYS), None)
        if idx is None or len(parts) <= idx + 1:
            continue
        tag = ".".join(parts[:idx + 1])
        b = int(parts[idx + 1])
        rel = float((cur[k] - w0.float()).norm() / (w0.float().norm() + 1e-12))
        by_mod.setdefault(tag, {}).setdefault(b, []).append((k, cur[k], w0.float(), rel))
    stats = {}
    for tag, per_b in by_mod.items():
        drifts = {str(b): float(np.mean([x[3] for x in items]))
                  for b, items in per_b.items()}
        spread = None
        bs = sorted(per_b)
        if len(bs) >= 2:
            vals = []
            for i in range(len(bs)):
                for j in range(i + 1, len(bs)):
                    for (k, wi, w0i, _), (k2, wj, _, _) in zip(per_b[bs[i]], per_b[bs[j]]):
                        vals.append(float((wi - wj).norm() / (w0i.norm() + 1e-12)))
            spread = float(np.mean(vals))
        stats[tag] = {"drift": drifts, "band_spread": spread}
    all_d = [v for d in [s["drift"] for s in stats.values()] for v in d.values()]
    all_s = [s["band_spread"] for s in stats.values() if s["band_spread"] is not None]
    return {"per_module": stats, "mean_drift": float(np.mean(all_d)) if all_d else None,
            "mean_spread": float(np.mean(all_s)) if all_s else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, default=Path("runs/F_nores/best.pt"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--test-npz", type=Path, default=None)
    ap.add_argument("--base-test-npz", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=2e-4)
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
    ap.add_argument("--eval-every", type=int, default=1)
    ap.add_argument("--test-coral", type=int, default=74)
    ap.add_argument("--test-uieb", type=int, default=89)
    ap.add_argument("--test-euvp", type=int, default=120)
    ap.add_argument("--test-seed", type=int, default=42)
    ap.add_argument("--skip-test", action="store_true")
    ap.add_argument("--skip-val", action="store_true")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--amp", action="store_true", default=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tag", default="fdfef_bands_iso")
    args = ap.parse_args()

    args.band_edges = tuple(float(x) for x in args.band_edges.split(","))
    v7.set_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available())
                          else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    print(f"[iso] ckpt={args.ckpt} out={args.out_dir} device={device} lr={args.lr} "
          f"epochs={args.epochs} edges={args.band_edges} width={args.band_width}", flush=True)

    # load old + 3-band model, verify step-0 equivalence
    old_model, _, _, n_old, _ = xbench.load_model(args.ckpt, device)
    model, _, kwargs, n_param, _ = xbench.load_model(
        args.ckpt, device, convert_fdfef_bands=True)
    n_band = sum(p.numel() for p in model.parameters())
    torch.manual_seed(0)
    probe = torch.rand(1, 3, args.crop, args.crop, device=device)
    with torch.inference_mode():
        o_old = old_model(probe).float()
        o_band = model(probe).float()
    diff = (o_old - o_band).abs()
    print(f"[iso] params old={n_old/1e6:.3f}M band={n_band/1e6:.3f}M delta={n_band - n_old} "
          f"step0 max|diff|={diff.max().item():.3e} mean|diff|={diff.mean().item():.3e}",
          flush=True)
    if diff.max().item() > 2e-4:
        print("[iso] WARNING: step-0 diff above tolerance", flush=True)
    del old_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # freeze everything except band gates
    trainable = []
    for n, p in model.named_parameters():
        keep = any(t in n for t in TRAIN_KEYS)
        p.requires_grad_(keep)
        if keep:
            trainable.append(n)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    init = {k: v.detach().float().cpu().clone() for k, v in model.named_parameters()
            if v.requires_grad}
    print(f"[iso] trainable params={n_train} frozen={n_frozen} "
          f"n_tensors={len(trainable)} example={trainable[:2]}", flush=True)
    if n_train == 0:
        raise RuntimeError("no trainable band parameters found")

    # data
    train_ds = EnhancePairs(args.data, "train", crop=args.crop, augment=True)
    sampler = None
    if args.source_weight:
        wmap = {k.strip(): float(v) for k, v in
                (kv.split("=") for kv in args.source_weight.split(","))}
        srcs = [n.split("__", 1)[0] for n in train_ds.names]
        w = torch.tensor([wmap.get(s, 1.0) for s in srcs], dtype=torch.double)
        sampler = WeightedRandomSampler(w, num_samples=len(w), replacement=True)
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
    print(f"[iso] train={len(train_ds)} steps/ep={len(train_loader)} "
          f"val_subset={len(val_pairs)} test_subset={len(test_pairs)}", flush=True)

    res = {"args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
           "params_old": n_old, "params_band": n_band, "params_trainable": n_train,
           "params_frozen": n_frozen, "trainable_names": trainable,
           "step0_maxdiff": float(diff.max().item()),
           "val_base": None, "history": [], "best": None, "test": None,
           "band_stats_best": None, "gate_pass": False}

    def dump():
        if args.out_json:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")

    val_base = None
    if val_pairs:
        vb = eval_pairs(model, args.data, "val", val_pairs, device, tag="val-base")
        val_base = {"pooled_sample": vb["pooled_sample"], "groups": vb["groups"],
                    "weighted": vb["weighted"], "n": vb["n"]}
        res["val_base"] = val_base
        print(f"[iso] val base weighted={vb['weighted']:.4f} pooled={vb['pooled_sample']:.4f} "
              f"groups={ {k: round(v, 4) for k, v in vb['groups'].items()} }", flush=True)
        del vb
    dump()

    perceptual = v7.PerceptualLoss(device).to(device) if args.perceptual_weight > 0 else None
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=args.lr, weight_decay=args.wd)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=args.amp and device.type == "cuda")
    orig_ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)

    best_sel = float(val_base["weighted"]) if val_base else -1e9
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
        ep_row = {"epoch": ep, "train_loss": train_loss,
                  "seconds": round(time.time() - t0, 1), "val": None}
        print(f"[iso] epoch {ep}/{args.epochs} train_loss={train_loss:.5f} "
              f"({time.time()-t0:.0f}s)", flush=True)
        save_ckpt(args.out_dir / "last.pt", orig_ck, model, ep, args,
                  extra={"iso": True})

        do_eval = bool(val_pairs) and (ep % args.eval_every == 0 or ep == args.epochs)
        if do_eval:
            ev = eval_pairs(model, args.data, "val", val_pairs, device, tag=f"val-ep{ep}")
            row = {"pooled_sample": ev["pooled_sample"], "groups": ev["groups"],
                   "weighted": ev["weighted"], "n": ev["n"]}
            ep_row["val"] = row
            print(f"[iso] ep{ep} val weighted={row['weighted']:.4f} "
                  f"pooled={row['pooled_sample']:.4f} "
                  f"groups={ {k: round(v, 4) for k, v in row['groups'].items()} }", flush=True)
            if row["weighted"] > best_sel + 1e-6:
                best_sel = row["weighted"]
                best_ep = ep
                save_ckpt(args.out_dir / "best.pt", orig_ck, model, ep, args,
                          extra={"val": row, "iso": True})
                res["best"] = {"epoch": ep, "val_weighted": row["weighted"],
                               "val_pooled_sample": row["pooled_sample"],
                               "val_groups": row["groups"]}
                print(f"  -> new best val weighted {best_sel:.4f} (ep{ep})", flush=True)
        res["history"].append(ep_row)
        dump()

    if best_ep == 0:
        res["best"] = {"epoch": 0, "val_weighted": val_base["weighted"] if val_base else None,
                       "note": "no epoch beat step-0 on val (or val skipped)"}
        m0, _, _, _, _ = xbench.load_model(args.ckpt, device, convert_fdfef_bands=True)
        save_ckpt(args.out_dir / "step0.pt", orig_ck, m0, 0, args, extra={"iso": True})
        res["band_stats_best"] = band_stats(m0, init)
        m0.eval()
        if val_pairs and not args.skip_test:
            print("[iso] no improvement over step-0 on val; test skipped", flush=True)
            res["test"] = {"skipped": "no val improvement"}
        res["elapsed_s"] = round(time.time() - t_all, 1)
        dump()
        print(f"[iso] done in {time.time()-t_all:.0f}s best_ep=0 (no improvement)", flush=True)
        return

    best_ckpt = args.out_dir / "best.pt"
    bm, _, _, _, _ = xbench.load_model(best_ckpt, device)
    res["band_stats_best"] = band_stats(bm, init)
    print(f"[iso] band drift mean={res['band_stats_best']['mean_drift']:.5f} "
          f"spread={res['band_stats_best']['mean_spread']:.5f}", flush=True)
    bm.eval()
    if test_pairs:
        te = eval_pairs(bm, args.data, "test", test_pairs, device, tag="test")
        base_ps = None
        if args.base_test_npz and args.base_test_npz.exists():
            bz = np.load(args.base_test_npz, allow_pickle=True)
            names = np.asarray([n for _, n in test_pairs])
            if (bz["names"].shape == names.shape and (bz["names"] == names).all()
                    and "psnr_full_base" in bz.files):
                base_ps = bz["psnr_full_base"].astype(np.float64)
                print("[iso] base test psnr loaded from existing npz", flush=True)
        if base_ps is None:
            om, _, _, _, _ = xbench.load_model(args.ckpt, device)
            ob = eval_pairs(om, args.data, "test", test_pairs, device, tag="test-base")
            base_ps = ob["psnr"].astype(np.float64)
            print("[iso] base test psnr freshly evaluated", flush=True)
        new_ps = te["psnr"].astype(np.float64)
        grps = np.asarray([g for g, _ in test_pairs])
        delta_g = {}
        for g in GROUP_ORDER:
            m = grps == g
            if m.any():
                delta_g[g] = float((new_ps[m] - base_ps[m]).mean())
        wsum = sum(OFFICIAL_W[g] for g in delta_g)
        delta_w = float(sum(OFFICIAL_W[g] * delta_g[g] for g in delta_g) / wsum)
        res["test"] = {
            "pooled_sample": te["pooled_sample"], "groups": te["groups"],
            "weighted": te["weighted"], "n": len(new_ps), "best_epoch": best_ep,
            "delta_pooled": float((new_ps - base_ps).mean()),
            "delta_groups": delta_g, "delta_weighted": delta_w,
        }
        res["gate_pass"] = bool(delta_w >= 0.05 and delta_g.get("euvp", -9) >= 0.0)
        print(f"[iso] TEST(best ep{best_ep}) pooled={te['pooled_sample']:.4f} "
              f"weighted={te['weighted']:.4f} "
              f"groups={ {k: round(v, 4) for k, v in te['groups'].items()} }", flush=True)
        print(f"[iso] delta pooled={res['test']['delta_pooled']:+.4f} "
              f"groups={ {k: round(v, 4) for k, v in delta_g.items()} } "
              f"weighted={delta_w:+.4f} gate_pass={res['gate_pass']}", flush=True)
        if args.test_npz:
            np.savez(args.test_npz, names=np.asarray([n for _, n in test_pairs]),
                     groups=grps, psnr=new_ps, base_psnr=base_ps)
            print(f"[iso] test npz -> {args.test_npz}", flush=True)
    res["elapsed_s"] = round(time.time() - t_all, 1)
    dump()
    print(f"[iso] done in {time.time()-t_all:.0f}s best_ep={best_ep}", flush=True)


if __name__ == "__main__":
    main()
