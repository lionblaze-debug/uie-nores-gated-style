#!/usr/bin/env python3
"""v3: EUVP perceptual-protected staged fine-tune on top of the staged-v2 backbone.

Same staged schedule / sampling / EMA / dual-crop recipe as
`finetune_backbone_staged.py`, but starts from the staged-v2 checkpoint and
adds an EUVP protection against the frozen NORES teacher:
  - L1 anchor (large weight) to the teacher output on EUVP;
  - LPIPS anchor to the teacher output on EUVP (protects perceptual quality);
  - val selection: an epoch is eligible for `best.pt` only if its EMA val
    EUVP PSNR and EUVP LPIPS are both within tolerance of the teacher's val
    values (so the UIEB/coral gains cannot be bought with EUVP perceptual
    drift).

Staged unfreeze + eval-weight sampling + output anchor + multi-crop.
Starts from the frozen NORES (FineSSMLite wrapping RGBEnhancerV7) checkpoint and
trains it in three phases:
  phase 1: head only (FineSSM wrapper + decoder net.dec1/dec2 + out)
  phase 2: + encoder stage 3 (net.enc3) and SSM (net.ssm)
  phase 3: + early encoder (net.enc1, net.enc2)

Differences vs the previous replay fine-tune (finetune_uieb_replay.py):
  - group-wise learning rates and staged requires_grad schedule (no full unfreeze
    from step 0);
  - data sampling aligned with the official evaluation weights
    (coral 74 / UIEB 89 / EUVP 1189 = 0.0546 / 0.0656 / 0.8768);
  - dual-crop batches: 256 crop (batch 48) + 512 crop (batch 12) every epoch;
  - output anchor to the frozen base on selected groups (default euvp,coral);
  - EMA weights evaluated every epoch; best selected by weighted val PSNR.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parents[1] / "data" / "video131", HERE.parents[1] / "scripts",
           HERE.parent / "experiments" / "scripts"):
    if str(_p) not in sys.path and Path(_p).exists():
        sys.path.insert(0, str(_p))

import xbench  # noqa: E402
import train_rgb_v7 as v7  # noqa: E402
from finetune_uieb_replay import (  # noqa: E402
    GROUP_W, GROUPS, MIX_ORDER, GroupPairs, LabeledDataset, eval_crop_batched,
    eval_test_full, prepare_val_cache,
)

MULTS = {"head": 1.0}


def param_group(name: str) -> str:
    if name.startswith("net.enc1.") or name.startswith("net.enc2."):
        return "early"
    if name.startswith("net.enc3.") or name.startswith("net.ssm."):
        return "mid"
    return "head"


def make_loader(data: Path, crop: int, batch: int, steps: int, mix, seed: int,
                workers: int, device):
    dsets, weights = [], []
    for gi, g in enumerate(MIX_ORDER):
        ds = GroupPairs(data, "train", g, crop=crop, augment=True)
        if len(ds) == 0:
            raise SystemExit(f"no train pairs for {g}")
        dsets.append(LabeledDataset(ds, gi))
    concat = ConcatDataset(dsets)
    # mix order is uieb, euvp, coral
    for gi, ds in enumerate(dsets):
        weights.extend([mix[gi] / len(ds)] * len(ds))
    w = torch.tensor(weights, dtype=torch.double)
    num_samples = max(steps * batch, batch)
    gen = torch.Generator()
    gen.manual_seed(seed + crop)
    sampler = WeightedRandomSampler(w, num_samples=num_samples, replacement=True, generator=gen)
    kw = dict(num_workers=workers, pin_memory=device.type == "cuda", drop_last=True)
    if workers > 0:
        kw.update(persistent_workers=True, prefetch_factor=4, multiprocessing_context="spawn")
    loader = DataLoader(concat, batch_size=batch, sampler=sampler, **kw)
    counts = [len(d) for d in dsets]
    print(f"[staged] loader crop={crop} batch={batch} steps={steps} "
          f"train pairs (uieb,euvp,coral)={counts} workers={workers}", flush=True)
    return loader


@torch.inference_mode()
def eval_val(model, xs, ys, gs, device, batch: int = 32, lpips_fn=None):
    """Crop-256 val PSNR (all groups) + LPIPS per group when lpips_fn is given."""
    model.eval()
    n = len(xs)
    psnr = np.zeros(n, dtype=np.float64)
    lp = np.zeros(n, dtype=np.float64)
    for s in range(0, n, batch):
        e = min(s + batch, n)
        x = torch.from_numpy(xs[s:e]).permute(0, 3, 1, 2).to(device)
        y = torch.from_numpy(ys[s:e]).permute(0, 3, 1, 2).to(device)
        pred = model(x).float().clamp(0.0, 1.0)
        mse = ((pred - y) ** 2).flatten(1).mean(1).clamp_min(1e-12)
        psnr[s:e] = (10.0 * torch.log10(1.0 / mse)).cpu().numpy()
        if lpips_fn is not None:
            d = lpips_fn(pred * 2 - 1, y * 2 - 1)
            lp[s:e] = d.flatten().cpu().numpy()
    out = {
        "per_group": {g: float(psnr[gs == g].mean()) for g in GROUPS},
        "weighted": float(sum(GROUP_W[g] * psnr[gs == g].mean() for g in GROUPS)
                          / sum(GROUP_W.values())),
        "pooled": float(psnr.mean()), "n": int(n),
    }
    if lpips_fn is not None:
        out["lpips_per_group"] = {g: float(lp[gs == g].mean()) for g in GROUPS}
        out["lpips_pooled"] = float(lp.mean())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--stage-epochs", default=None,
                    help="explicit phase1,phase2 epoch counts; rest=phase3")
    ap.add_argument("--phase-ratio", default="3,5,12",
                    help="phase1,phase2,phase3 ratios when --stage-epochs is unset")
    ap.add_argument("--steps-small", type=int, default=16, help="256-crop steps per epoch")
    ap.add_argument("--steps-large", type=int, default=12, help="512-crop steps per epoch")
    ap.add_argument("--batch-small", type=int, default=48)
    ap.add_argument("--batch-large", type=int, default=12)
    ap.add_argument("--crop-small", type=int, default=256)
    ap.add_argument("--crop-large", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--mult-mid", type=float, default=0.5)
    ap.add_argument("--mult-early", type=float, default=0.25)
    ap.add_argument("--min-lr", type=float, default=2e-6)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--grad-w", type=float, default=0.1)
    ap.add_argument("--perc-w", type=float, default=0.05)
    ap.add_argument("--mix", default="0.0656,0.8768,0.0546", help="uieb,euvp,coral sampling")
    ap.add_argument("--anchor-w", type=float, default=0.5)
    ap.add_argument("--anchor-ckpt", type=Path, default=None,
                    help="teacher checkpoint for the anchor (default: same as --ckpt)")
    ap.add_argument("--anchor-lpips-w", type=float, default=0.0,
                    help="weight of LPIPS anchor to the teacher on anchor groups")
    ap.add_argument("--anchor-groups", default="euvp,coral")
    ap.add_argument("--anchor-w-uieb", type=float, default=0.0)
    ap.add_argument("--euvp-floor-tol", type=float, default=-1.0,
                    help="if >=0, best checkpoint must keep selected val EUVP PSNR >= ref - tol")
    ap.add_argument("--euvp-lpips-tol", type=float, default=-1.0,
                    help="if >=0, best checkpoint must keep selected val EUVP LPIPS <= ref + tol")
    ap.add_argument("--ema", type=float, default=0.995)
    ap.add_argument("--select", choices=["ema", "raw"], default="ema")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-batch", type=int, default=32)
    ap.add_argument("--val-limit", type=int, default=0)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--eval-test", action="store_true")
    ap.add_argument("--test-limit", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0, help="smoke cap batches per loader")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    mix = [float(x) for x in args.mix.split(",")]
    if len(mix) != 3 or sum(mix) <= 0:
        raise SystemExit("--mix needs uieb,euvp,coral weights")
    mix = [m / sum(mix) for m in mix]
    anchor_w_by_gid = {"uieb": args.anchor_w_uieb, "euvp": args.anchor_w,
                       "coral": args.anchor_w}
    ag = {s.strip() for s in args.anchor_groups.split(",") if s.strip()}
    for g in (g for g in ("uieb", "euvp", "coral") if g not in ag):
        anchor_w_by_gid[g] = 0.0
    anchor_ids = [i for i, g in enumerate(MIX_ORDER) if anchor_w_by_gid[g] > 0]

    if args.stage_epochs:
        st = [int(x) for x in args.stage_epochs.split(",")]
        e1 = max(0, st[0])
        e2 = max(e1, st[0] + (st[1] if len(st) > 1 else 0))
    else:
        pr = [float(x) for x in args.phase_ratio.split(",")]
        if len(pr) != 3 or sum(pr) <= 0:
            raise SystemExit("--phase-ratio needs 3 non-negative ratios")
        pr = [x / sum(pr) for x in pr]
        e1 = max(1, int(math.floor(args.epochs * pr[0] + 0.5)))
        e2 = max(e1 + 1, int(math.floor(args.epochs * (pr[0] + pr[1]) + 0.5)))
        e2 = min(e2, args.epochs)
    print(f"[staged] mix uieb/euvp/coral={['%.4f' % m for m in mix]} lr={args.lr} "
          f"anchor={anchor_w_by_gid} euvp_floor_tol={args.euvp_floor_tol} "
          f"stages=({e1},{e2})/{args.epochs} "
          f"crops={args.crop_small}x{args.batch_small} x{args.steps_small} + "
          f"{args.crop_large}x{args.batch_large} x{args.steps_large} ema={args.ema}",
          flush=True)

    v7.set_seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    model, meta, kwargs, n_param, _ = xbench.load_model(args.ckpt, device)
    for name, p in model.named_parameters():
        p.requires_grad_(True)
    n_group = {"head": 0, "mid": 0, "early": 0}
    for name, p in model.named_parameters():
        n_group[param_group(name)] += p.numel()
    print(f"[staged] loaded {args.ckpt} params={n_param/1e6:.3f}M "
          f"groups head/mid/early={n_group['head']/1e6:.3f}/"
          f"{n_group['mid']/1e6:.3f}/{n_group['early']/1e6:.3f}M "
          f"epoch={meta.get('epoch')} val={meta.get('val_loss')}", flush=True)

    anchor_ckpt = args.anchor_ckpt or args.ckpt
    base_model = None
    if anchor_ids:
        base_model, _, _, _, _ = xbench.load_model(anchor_ckpt, device)
        base_model.eval()
        for p in base_model.parameters():
            p.requires_grad_(False)
        print(f"[staged] frozen anchor teacher {anchor_ckpt} on gids={anchor_ids} "
              f"weights={anchor_w_by_gid} lpips_w={args.anchor_lpips_w}", flush=True)

    lpips_fn = None
    if args.anchor_lpips_w > 0 or args.euvp_lpips_tol >= 0:
        import lpips as lpips_lib
        lpips_fn = lpips_lib.LPIPS(net="alex").to(device).eval()
        for p in lpips_fn.parameters():
            p.requires_grad_(False)
        print("[staged] LPIPS (alex) loaded for anchor/val", flush=True)

    loader_small = make_loader(args.data, args.crop_small, args.batch_small, args.steps_small,
                               mix, args.seed, args.workers, device)
    loader_large = None
    if args.steps_large > 0:
        lw = max(1, args.workers // 2) if args.workers > 0 else 0
        loader_large = make_loader(args.data, args.crop_large, args.batch_large, args.steps_large,
                                   mix, args.seed, lw, device)

    xs, ys, gs, _val_names = prepare_val_cache(args.data, size=256,
                                              workers=max(args.workers, 1), limit=args.val_limit)

    perceptual = v7.PerceptualLoss(device) if args.perc_w > 0 else None

    opt = torch.optim.AdamW([
        {"params": [p for n, p in model.named_parameters() if param_group(n) == "head"],
         "lr": args.lr, "mult": 1.0, "name": "head"},
        {"params": [p for n, p in model.named_parameters() if param_group(n) == "mid"],
         "lr": args.lr * args.mult_mid, "mult": args.mult_mid, "name": "mid"},
        {"params": [p for n, p in model.named_parameters() if param_group(n) == "early"],
         "lr": args.lr * args.mult_early, "mult": args.mult_early, "name": "early"},
    ], weight_decay=args.wd)

    try:
        scaler = torch.amp.GradScaler("cuda", enabled=(not args.no_amp) and device.type == "cuda")
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=(not args.no_amp) and device.type == "cuda")
    amp_on = (not args.no_amp) and device.type == "cuda"

    orig_ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    ema_model = None
    if args.ema > 0:
        ema_model = copy.deepcopy(model)
        for p in ema_model.parameters():
            p.requires_grad_(False)
        ema_model.eval()
    ema_pairs = list(zip(ema_model.parameters(), model.parameters())) if ema_model is not None else []

    step0 = eval_val(model, xs, ys, gs, device, args.val_batch, lpips_fn)
    print(f"[staged] step0 val crop256 weighted={step0['weighted']:.4f} "
          f"groups={ {k: round(v, 4) for k, v in step0['per_group'].items()} }"
          + (f" lpips={ {k: round(v, 5) for k, v in step0['lpips_per_group'].items()} }"
             if lpips_fn is not None else ""), flush=True)
    # protection reference: the frozen teacher when provided, else step0
    ref_val = step0
    if base_model is not None and anchor_ckpt != args.ckpt:
        ref_val = eval_val(base_model, xs, ys, gs, device, args.val_batch, lpips_fn)
        print(f"[staged] teacher val ref weighted={ref_val['weighted']:.4f} "
              f"euvp_psnr={ref_val['per_group']['euvp']:.4f} "
              + (f"euvp_lpips={ref_val['lpips_per_group']['euvp']:.5f}"
                 if lpips_fn is not None else ""), flush=True)

    def set_phase(ep: int):
        if ep <= e1:
            active = {"head"}
        elif ep <= e2:
            active = {"head", "mid"}
        else:
            active = {"head", "mid", "early"}
        for n, p in model.named_parameters():
            p.requires_grad_(param_group(n) in active)
        ntr = sum(p.numel() for p in model.parameters() if p.requires_grad)
        return active, ntr

    best_val = -1e9
    best_ep = 0
    best_val_any, best_ep_any = -1e9, 0
    best_ck_any = None
    best_val_at_best = -1e9
    hist = []
    lp_acc = [0.0]

    def run_batches(loader, label):
        tot, cnt, anc = 0.0, 0, 0.0
        nstep = 0
        for rgb, tgt, gid in loader:
            rgb = rgb.to(device, non_blocking=True)
            tgt = tgt.to(device, non_blocking=True)
            gid = gid.to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=amp_on):
                pred = model(rgb)
                loss = F.l1_loss(pred, tgt) + args.grad_w * v7.gradient_loss(pred, tgt)
                if perceptual is not None:
                    loss = loss + args.perc_w * perceptual(pred, tgt)
                if base_model is not None:
                    for aid in anchor_ids:
                        w = anchor_w_by_gid[MIX_ORDER[aid]]
                        m = gid == aid
                        if m.any():
                            with torch.no_grad():
                                bp = base_model(rgb[m]).detach()
                            al = F.l1_loss(pred[m], bp)
                            loss = loss + w * al
                            anc += float(al.item()) * int(m.sum())
                            if lpips_fn is not None and args.anchor_lpips_w > 0:
                                with torch.cuda.amp.autocast(enabled=False):
                                    lp = lpips_fn(pred[m].float() * 2 - 1,
                                                  bp.float() * 2 - 1).mean()
                                loss = loss + args.anchor_lpips_w * lp
                                lp_acc[0] += float(lp.item()) * int(m.sum())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if ema_model is not None:
                with torch.no_grad():
                    for pe, p in ema_pairs:
                        if p.requires_grad:
                            pe.mul_(args.ema).add_(p.detach(), alpha=1.0 - args.ema)
            tot += float(loss.item()) * rgb.size(0)
            cnt += rgb.size(0)
            nstep += 1
            if args.max_steps and nstep >= args.max_steps:
                break
        return tot, cnt, anc, nstep

    for ep in range(1, args.epochs + 1):
        active, ntr = set_phase(ep)
        frac = (ep - 1) / max(args.epochs, 1)
        min_ratio = args.min_lr / max(args.lr, 1e-12)
        cos = min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * frac))
        for g in opt.param_groups:
            g["lr"] = args.lr * g["mult"] * cos
        model.train()
        lp_acc[0] = 0.0
        te = time.time()
        tot, cnt, anc, ns = run_batches(loader_small, "s")
        if loader_large is not None:
            tot2, cnt2, anc2, ns2 = run_batches(loader_large, "l")
            tot += tot2; cnt += cnt2; anc += anc2; ns += ns2
        train_loss = tot / max(cnt, 1)
        t_train = time.time() - te
        val_raw = eval_val(model, xs, ys, gs, device, args.val_batch, lpips_fn)
        val_ema = eval_val(ema_model, xs, ys, gs, device, args.val_batch, lpips_fn) \
            if ema_model is not None else None
        sel = val_ema if (args.select == "ema" and val_ema is not None) else val_raw
        val_w = sel["weighted"]
        sel_euvp = float(sel["per_group"]["euvp"])
        ref_euvp = float(ref_val["per_group"]["euvp"])
        euvp_floor_ok = (args.euvp_floor_tol < 0) or (sel_euvp >= ref_euvp - args.euvp_floor_tol)
        sel_lp = float(sel["lpips_per_group"]["euvp"]) if lpips_fn is not None else float("nan")
        ref_lp = float(ref_val["lpips_per_group"]["euvp"]) if lpips_fn is not None else float("nan")
        lp_ok = (args.euvp_lpips_tol < 0) or (sel_lp <= ref_lp + args.euvp_lpips_tol)
        gate_ok = bool(euvp_floor_ok and lp_ok)
        hist.append({
            "epoch": ep, "phase": sorted(active), "trainable": int(ntr),
            "train_loss": train_loss, "anchor_l1_x_samples": anc / max(cnt, 1),
            "anchor_lpips_x_samples": (lp_acc[0] / max(cnt, 1)) if lpips_fn is not None else None,
            "lr_head": opt.param_groups[0]["lr"], "lr_mid": opt.param_groups[1]["lr"],
            "lr_early": opt.param_groups[2]["lr"],
            "val_raw_weighted": val_raw["weighted"], "val_raw_groups": val_raw["per_group"],
            "val_ema_weighted": val_ema["weighted"] if val_ema else None,
            "val_ema_groups": val_ema["per_group"] if val_ema else None,
            "val_raw_lpips": val_raw.get("lpips_per_group"),
            "val_ema_lpips": val_ema.get("lpips_per_group") if val_ema else None,
            "sel_euvp": sel_euvp, "ref_euvp": ref_euvp,
            "sel_euvp_lpips": sel_lp, "ref_euvp_lpips": ref_lp,
            "euvp_floor_ok": bool(euvp_floor_ok), "euvp_lpips_ok": bool(lp_ok),
            "euvp_protect_ok": gate_ok,
            "sec_train": round(t_train, 1), "steps": ns,
        })
        print(f"[staged] ep {ep}/{args.epochs} phase={sorted(active)} tr={ntr/1e6:.2f}M "
              f"loss={train_loss:.5f} anchor={anc/max(cnt,1):.5f} "
              f"val_raw={val_raw['weighted']:.4f} (c {val_raw['per_group']['coral']:.3f} "
              f"u {val_raw['per_group']['uieb']:.3f} e {val_raw['per_group']['euvp']:.3f}) "
              + (f"val_ema={val_ema['weighted']:.4f} (c {val_ema['per_group']['coral']:.3f} "
                 f"u {val_ema['per_group']['uieb']:.3f} e {val_ema['per_group']['euvp']:.3f}) "
                 if val_ema is not None else "")
              + (f"euvp_lp={sel_lp:.5f}(ref {ref_lp:.5f}) "
                 if lpips_fn is not None else "")
              + f"euvp_ok={int(euvp_floor_ok)} lp_ok={int(lp_ok)} "
              + f"lr={opt.param_groups[0]['lr']:.2e} t={t_train:.0f}s", flush=True)
        src = ema_model if (args.select == "ema" and ema_model is not None) else model
        ck = None
        if val_w > best_val_any:
            best_val_any, best_ep_any = val_w, ep
            best_ck_any = dict(orig_ck)
            best_ck_any["model"] = {k: v.detach().cpu().clone() for k, v in src.state_dict().items()}
        if val_w > best_val and gate_ok:
            best_val, best_ep = val_w, ep
            ck = dict(orig_ck)
            ck["model"] = {k: v.detach().cpu().clone() for k, v in src.state_dict().items()}
            ck["epoch"] = int(orig_ck.get("epoch", 0)) + ep
            ck["staged_val_weighted"] = float(val_w)
            ck["staged_epoch"] = ep
            ck["staged_select"] = args.select
            ck["staged_euvp_floor_ok"] = True
            torch.save(ck, args.out / "best.pt")
            print(f"[staged] new best ep{ep} val_w={val_w:.4f} -> {args.out/'best.pt'}", flush=True)
        (args.out / "history.json").write_text(json.dumps({
            "hist": hist, "best_epoch": best_ep, "best_val_weighted": best_val,
            "best_epoch_any": best_ep_any, "best_val_any": best_val_any,
            "step0": step0, "ref_val": ref_val, "anchor_ckpt": str(anchor_ckpt),
            "euvp_lpips_tol": args.euvp_lpips_tol, "anchor_lpips_w": args.anchor_lpips_w,
            "args": vars(args), "mix": mix,
            "anchor_w_by_gid": anchor_w_by_gid}, indent=2, default=str), encoding="utf-8")

    for tag, src in (("last", model), ("last_ema", ema_model)):
        if src is None:
            continue
        ck = dict(orig_ck)
        ck["model"] = {k: v.detach().cpu().clone() for k, v in src.state_dict().items()}
        ck["staged_epoch"] = args.epochs
        torch.save(ck, args.out / f"{tag}.pt")
    if best_ep == 0:
        # no epoch satisfied the optional EUVP floor: preserve slate fallback
        print(f"[staged] WARN no epoch met EUVP floor; fallback to unconstrained best ep{best_ep_any}",
              flush=True)
        best_val, best_ep = best_val_any, best_ep_any
        if best_ck_any is not None:
            best_ck_any["epoch"] = int(orig_ck.get("epoch", 0)) + best_ep_any
            best_ck_any["staged_val_weighted"] = float(best_val_any)
            best_ck_any["staged_epoch"] = best_ep_any
            best_ck_any["staged_select"] = args.select
            best_ck_any["staged_euvp_floor_ok"] = False
            torch.save(best_ck_any, args.out / "best.pt")
    print(f"[staged] done {time.time()-t0:.0f}s best_ep={best_ep} best_val={best_val:.4f} "
          f"(any_ep={best_ep_any} any_val={best_val_any:.4f})", flush=True)

    if args.eval_test:
        best_model, _, _, _, _ = xbench.load_model(args.out / "best.pt", device)
        summary, names, grp, psnr, ssim = eval_test_full(best_model, args.data, device,
                                                         limit=args.test_limit)
        sel = hist[best_ep - 1] if 0 < best_ep <= len(hist) else {}
        summary.update({
            "tag": "staged_unfreeze_best", "best_epoch": best_ep,
            "best_val_weighted_crop256": best_val,
            "step0_val_weighted_crop256": step0["weighted"],
            "step0_val_groups": step0["per_group"],
            "best_epoch_any": best_ep_any, "best_val_any": best_val_any,
            "euvp_floor_tol": args.euvp_floor_tol,
            "best_euvp_floor_ok": bool(hist[best_ep - 1].get("euvp_floor_ok", True)) if 0 < best_ep <= len(hist) else None,
            "best_euvp_lpips_ok": bool(hist[best_ep - 1].get("euvp_lpips_ok", True)) if 0 < best_ep <= len(hist) else None,
            "euvp_lpips_tol": args.euvp_lpips_tol, "anchor_lpips_w": args.anchor_lpips_w,
            "ref_val": ref_val, "mix": mix, "anchor_w_by_gid": anchor_w_by_gid,
            "val_at_best_raw": sel.get("val_raw_weighted"),
            "val_at_best_ema": sel.get("val_ema_weighted"),
        })
        (args.out / "test_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        np.savez_compressed(args.out / "test_pred_metrics.npz", names=np.array(names),
                            groups=grp, psnr=psnr, ssim=ssim)
        print("[staged] TEST SUMMARY " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
