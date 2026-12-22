"""Plan 4 screen: fine-tune NORES with multi-scale FFT-magnitude L1 loss.

Loss = L1 + 0.1 * gradient_loss + 0.05 * perceptual + fft_w * multiscale
relative FFT-magnitude L1 (scales 1, 2, 4; each scale normalised by the
target's mean magnitude so scales contribute evenly).

All trainable parameters start from runs/F_nores/best.pt (same model as the
3-band experiments).  Checkpoints are selected on the full-resolution val
subset (130 pairs, official domain weights); if no epoch beats step-0 on val,
test is skipped and the run fails.  Test = Stage-A 283-pair subset, judgement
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
from finetune_fdfef_bands import GROUP_ORDER, OFFICIAL_W, eval_pairs, list_pairs  # noqa: E402


def spec_loss(pred, tgt, scales=(1, 2, 4)):
    """Mean relative FFT-magnitude L1 across spatial scales."""
    p = pred.float()
    t = tgt.float()
    tot = 0.0
    n = 0
    for s in scales:
        ps = F.avg_pool2d(p, s) if s > 1 else p
        ts = F.avg_pool2d(t, s) if s > 1 else t
        fp = torch.fft.rfft2(ps, norm="ortho").abs()
        ft = torch.fft.rfft2(ts, norm="ortho").abs()
        tot = tot + (fp - ft).abs().mean() / (ft.mean() + 1e-6)
        n += 1
    return tot / max(n, 1)


def save_ckpt(path: Path, orig_ck: dict, model, epoch: int, args, extra: dict | None = None):
    ck = dict(orig_ck)
    ck["model"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    ck["epoch"] = int(orig_ck.get("epoch", 0)) + int(epoch)
    info = {"from": str(args.ckpt), "ft_epoch": int(epoch), "lr": args.lr,
            "loss": f"L1+0.1grad+0.05perc+{args.fft_w}fft(s{args.fft_scales})",
            "fft_w": args.fft_w, "fft_scales": list(args.fft_scales),
            "tag": args.tag}
    if extra:
        info.update(extra)
    ck["freq_loss_finetune"] = info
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
    ap.add_argument("--base-test-npz", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--perceptual-weight", type=float, default=0.05)
    ap.add_argument("--grad-weight", type=float, default=0.1)
    ap.add_argument("--fft-w", type=float, default=0.1)
    ap.add_argument("--fft-scales", default="1,2,4")
    ap.add_argument("--source-weight", default="video=5")
    ap.add_argument("--val-coral", type=int, default=30)
    ap.add_argument("--val-uieb", type=int, default=40)
    ap.add_argument("--val-euvp", type=int, default=60)
    ap.add_argument("--val-seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=2)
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
    ap.add_argument("--tag", default="freq_loss")
    args = ap.parse_args()
    args.fft_scales = tuple(int(x) for x in args.fft_scales.split(","))

    v7.set_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available())
                          else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    print(f"[fl] ckpt={args.ckpt} out={args.out_dir} device={device} lr={args.lr} "
          f"epochs={args.epochs} fft_w={args.fft_w} scales={args.fft_scales}", flush=True)

    model, meta, kwargs, n_param, _ = xbench.load_model(args.ckpt, device)
    print(f"[fl] params={n_param/1e6:.3f}M fdfef_bands={meta.get('fdfef_bands')}", flush=True)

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
    print(f"[fl] train={len(train_ds)} steps/ep={len(train_loader)} "
          f"val_subset={len(val_pairs)} test_subset={len(test_pairs)}", flush=True)

    res = {"args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
           "params": n_param, "val_base": None, "history": [], "best": None,
           "test": None, "gate_pass": False}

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
        print(f"[fl] val base weighted={vb['weighted']:.4f} pooled={vb['pooled_sample']:.4f} "
              f"groups={ {k: round(v, 4) for k, v in vb['groups'].items()} }", flush=True)
        del vb
    dump()

    perceptual = v7.PerceptualLoss(device).to(device) if args.perceptual_weight > 0 else None
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=args.amp and device.type == "cuda")
    orig_ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)

    best_sel = float(val_base["weighted"]) if val_base else -1e9
    best_ep = 0
    for ep in range(1, args.epochs + 1):
        model.train()
        tot, tot_l1, tot_gr, tot_pc, tot_fft, cnt, t0 = 0.0, 0.0, 0.0, 0.0, 0.0, 0, time.time()
        for step, batch in enumerate(train_loader, 1):
            rgb = batch[0].to(device, non_blocking=True)
            tgt = batch[1].to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=args.amp and device.type == "cuda"):
                pred = model(rgb)
                l1 = F.l1_loss(pred, tgt)
                gr = v7.gradient_loss(pred, tgt)
                loss = l1 + args.grad_weight * gr
                pc = torch.zeros((), device=device)
                if perceptual is not None:
                    pc = perceptual(pred, tgt)
                    loss = loss + args.perceptual_weight * pc
                ff = spec_loss(pred, tgt, args.fft_scales)
                loss = loss + args.fft_w * ff
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            bs = rgb.size(0)
            tot += float(loss.item()) * bs
            tot_l1 += float(l1.item()) * bs
            tot_gr += float(gr.item()) * bs
            tot_pc += float(pc.item()) * bs
            tot_fft += float(ff.item()) * bs
            cnt += bs
            if step % 50 == 0:
                el = time.time() - t0
                print(f"  [ep{ep}] step {step}/{len(train_loader)} loss={tot/cnt:.5f} "
                      f"l1={tot_l1/cnt:.5f} fft={tot_fft/cnt:.5f} {el:.0f}s ({el/step:.2f}s/step)",
                      flush=True)
            if args.max_steps and step >= args.max_steps:
                break
        train_loss = tot / max(cnt, 1)
        ep_row = {"epoch": ep, "train_loss": train_loss,
                  "l1": tot_l1 / max(cnt, 1), "grad": tot_gr / max(cnt, 1),
                  "perc": tot_pc / max(cnt, 1), "fft": tot_fft / max(cnt, 1),
                  "seconds": round(time.time() - t0, 1), "val": None}
        print(f"[fl] epoch {ep}/{args.epochs} loss={train_loss:.5f} "
              f"(l1={ep_row['l1']:.5f} fft={ep_row['fft']:.5f}) {time.time()-t0:.0f}s",
              flush=True)
        save_ckpt(args.out_dir / "last.pt", orig_ck, model, ep, args)

        do_eval = bool(val_pairs) and (ep % args.eval_every == 0 or ep == args.epochs)
        if do_eval:
            ev = eval_pairs(model, args.data, "val", val_pairs, device, tag=f"val-ep{ep}")
            row = {"pooled_sample": ev["pooled_sample"], "groups": ev["groups"],
                   "weighted": ev["weighted"], "n": ev["n"]}
            ep_row["val"] = row
            print(f"[fl] ep{ep} val weighted={row['weighted']:.4f} "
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
        dump()

    if best_ep == 0:
        res["best"] = {"epoch": 0, "val_weighted": val_base["weighted"] if val_base else None,
                       "note": "no epoch beat step-0 on val (or val skipped)"}
        res["test"] = {"skipped": "no val improvement"}
        res["elapsed_s"] = round(time.time() - t_all, 1)
        dump()
        print(f"[fl] no improvement over step-0 on val; test skipped ({time.time()-t_all:.0f}s)",
              flush=True)
        return

    bm, _, _, _, _ = xbench.load_model(args.out_dir / "best.pt", device)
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
                print("[fl] base test psnr loaded from existing npz", flush=True)
        if base_ps is None:
            om, _, _, _, _ = xbench.load_model(args.ckpt, device)
            ob = eval_pairs(om, args.data, "test", test_pairs, device, tag="test-base")
            base_ps = ob["psnr"].astype(np.float64)
            print("[fl] base test psnr freshly evaluated", flush=True)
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
        print(f"[fl] TEST(best ep{best_ep}) pooled={te['pooled_sample']:.4f} "
              f"weighted={te['weighted']:.4f} "
              f"groups={ {k: round(v, 4) for k, v in te['groups'].items()} }", flush=True)
        print(f"[fl] delta pooled={res['test']['delta_pooled']:+.4f} "
              f"groups={ {k: round(v, 4) for k, v in delta_g.items()} } "
              f"weighted={delta_w:+.4f} gate_pass={res['gate_pass']}", flush=True)
        if args.test_npz:
            np.savez(args.test_npz, names=np.asarray([n for _, n in test_pairs]),
                     groups=grps, psnr=new_ps, base_psnr=base_ps)
            print(f"[fl] test npz -> {args.test_npz}", flush=True)
    res["elapsed_s"] = round(time.time() - t_all, 1)
    dump()
    print(f"[fl] done in {time.time()-t_all:.0f}s best_ep={best_ep}", flush=True)


if __name__ == "__main__":
    main()
