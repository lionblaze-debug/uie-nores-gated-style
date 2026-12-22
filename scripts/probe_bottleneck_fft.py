"""Plan 1 learnability probe: zero-init parallel FFT branch at the bottleneck.

A lightweight FDFEF-style frequency residual branch is attached to the NORES
bottleneck *in parallel* with the existing SimpleSSM:

    x3 = enc3(x2)
    x3_out = ssm(x3) + bottleneck_fft(x3)      # FFT branch zero-init -> step-0 equal

Only the new branch (~83K params) is trained; the NORES backbone and FineSSM
head stay frozen.  Loss = original recipe (L1 + 0.1 grad + 0.05 perceptual).
If no epoch beats step-0 on the 130-pair official-weighted val subset, test
is skipped (learnability fails).  If it does, the Stage-A 283 test subset is
evaluated with the same gate: official-weighted delta >= +0.05 and
delta_euvp >= 0.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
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


class BottleneckFFT(nn.Module):
    """Zero-init frequency residual branch for the bottleneck feature.

    FDFEF-style amplitude / phase 1x1 gates applied to the rfft2 spectrum
    (weights shared across frequency bins, norm=ortho), fused with the spatial
    input via a 1x1 bottleneck.  The last conv is zero-initialised so the
    branch emits exactly 0 at step 0 (output equals the untouched NORES).
    """

    def __init__(self, channels: int = 128, hidden: int | None = None,
                 use_phase: bool = True):
        super().__init__()
        self.channels = int(channels)
        self.hidden = int(hidden or max(channels // 4, 16))
        self.use_phase = bool(use_phase)

        def _gate(sigmoid: bool):
            layers = [nn.Conv2d(channels, self.hidden, 1),
                      nn.LeakyReLU(0.1, inplace=True),
                      nn.Conv2d(self.hidden, channels, 1)]
            if sigmoid:
                layers.append(nn.Sigmoid())
            return nn.Sequential(*layers)

        self.amp_gate = _gate(True)
        self.phase_gate = _gate(False) if self.use_phase else None
        self.fuse = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(channels, channels, 1),
        )
        nn.init.zeros_(self.fuse[-1].weight)
        nn.init.zeros_(self.fuse[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_dtype = x.dtype
        with torch.cuda.amp.autocast(enabled=False):
            xf = x.float()
            fft = torch.fft.rfft2(xf, norm="ortho")
            mag = fft.abs()
            phase = fft.angle()
            mag_e = mag * (1.0 + self.amp_gate(mag))
            if self.phase_gate is not None:
                phase = phase + 0.1 * torch.tanh(self.phase_gate(mag))
            x_freq = torch.fft.irfft2(mag_e * torch.exp(1j * phase),
                                      s=xf.shape[-2:], norm="ortho")
            res = self.fuse(torch.cat([xf, x_freq], dim=1))
        return res.to(out_dtype)


def save_branch(path: Path, branch: BottleneckFFT, cfg: dict, extra: dict | None = None):
    d = {"branch_state": {k: v.detach().cpu().clone()
                          for k, v in branch.state_dict().items()},
         "cfg": cfg}
    if extra:
        d.update(extra)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(d, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, default=Path("runs/F_nores/best.pt"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--test-npz", type=Path, default=None)
    ap.add_argument("--base-test-npz", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--perceptual-weight", type=float, default=0.05)
    ap.add_argument("--grad-weight", type=float, default=0.1)
    ap.add_argument("--hidden", type=int, default=0,
                    help="branch hidden channels (0 -> channels//4)")
    ap.add_argument("--no-phase", action="store_true")
    ap.add_argument("--source-weight", default="video=5")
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
    ap.add_argument("--tag", default="bottleneck_fft")
    args = ap.parse_args()

    v7.set_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available())
                          else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    print(f"[bnfft] ckpt={args.ckpt} out={args.out_dir} device={device} lr={args.lr} "
          f"epochs={args.epochs}", flush=True)

    model, meta, kwargs, n_param, _ = xbench.load_model(args.ckpt, device)
    net = getattr(model, "net", None)
    if net is None or not hasattr(net, "ssm"):
        raise RuntimeError("expected FineSSMLite-wrapped NORES with net.ssm")
    c3 = net.enc3.fdfef.spatial_fuse[0].in_channels // 2 if hasattr(net.enc3, "fdfef") \
        else net.out.in_channels
    print(f"[bnfft] backbone params={n_param/1e6:.3f}M bottleneck channels={c3}", flush=True)

    branch = BottleneckFFT(c3, hidden=args.hidden or None,
                           use_phase=not args.no_phase).to(device)
    n_branch = sum(p.numel() for p in branch.parameters())
    print(f"[bnfft] branch params={n_branch} hidden={branch.hidden} "
          f"phase={branch.use_phase}", flush=True)

    # freeze backbone
    for p in model.parameters():
        p.requires_grad_(False)
    branch.requires_grad_(True)

    # step-0 equivalence check (before hook + after hook, both should match)
    torch.manual_seed(0)
    probe = torch.rand(1, 3, args.crop, args.crop, device=device)
    model.eval()
    branch.eval()
    with torch.inference_mode():
        o_ref = model(probe).float()
        def hook(mod, inputs, output):
            add = branch(inputs[0]).to(output.dtype)
            return output + add
        handle = net.ssm.register_forward_hook(hook)
        o_hook = model(probe).float()
    diff = (o_ref - o_hook).abs()
    print(f"[bnfft] step0 equivalence max|diff|={diff.max().item():.3e} "
          f"mean|diff|={diff.mean().item():.3e}", flush=True)
    if diff.max().item() > 1e-5:
        print("[bnfft] WARNING: step-0 diff above tolerance", flush=True)
    branch.train()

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
    print(f"[bnfft] train={len(train_ds)} steps/ep={len(train_loader)} "
          f"val_subset={len(val_pairs)} test_subset={len(test_pairs)}", flush=True)

    res = {"args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
           "params_backbone": n_param, "params_branch": n_branch,
           "step0_maxdiff": float(diff.max().item()),
           "val_base": None, "history": [], "best": None, "test": None,
           "gate_pass": False, "learnable": False}

    def dump():
        if args.out_json:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")

    cfg = {"channels": int(c3), "hidden": int(branch.hidden),
           "use_phase": bool(branch.use_phase), "hook_module": "net.ssm",
           "mode": "parallel_add", "from": str(args.ckpt)}

    val_base = None
    if val_pairs:
        vb = eval_pairs(model, args.data, "val", val_pairs, device, tag="val-base")
        val_base = {"pooled_sample": vb["pooled_sample"], "groups": vb["groups"],
                    "weighted": vb["weighted"], "n": vb["n"]}
        res["val_base"] = val_base
        print(f"[bnfft] val base weighted={vb['weighted']:.4f} pooled={vb['pooled_sample']:.4f} "
              f"groups={ {k: round(v, 4) for k, v in vb['groups'].items()} }", flush=True)
        del vb
    dump()

    perceptual = v7.PerceptualLoss(device).to(device) if args.perceptual_weight > 0 else None
    opt = torch.optim.AdamW([p for p in branch.parameters() if p.requires_grad],
                            lr=args.lr, weight_decay=args.wd)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=args.amp and device.type == "cuda")

    best_sel = float(val_base["weighted"]) if val_base else -1e9
    best_ep = 0
    for ep in range(1, args.epochs + 1):
        model.eval()  # frozen backbone: keep norm stats fixed & dropout off
        branch.train()
        tot, tot_l1, cnt, t0 = 0.0, 0.0, 0, time.time()
        for step, batch in enumerate(train_loader, 1):
            rgb = batch[0].to(device, non_blocking=True)
            tgt = batch[1].to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=args.amp and device.type == "cuda"):
                pred = model(rgb)
                l1 = F.l1_loss(pred, tgt)
                loss = l1 + args.grad_weight * v7.gradient_loss(pred, tgt)
                if perceptual is not None:
                    loss = loss + args.perceptual_weight * perceptual(pred, tgt)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            bs = rgb.size(0)
            tot += float(loss.item()) * bs
            tot_l1 += float(l1.item()) * bs
            cnt += bs
            if step % 50 == 0:
                el = time.time() - t0
                print(f"  [ep{ep}] step {step}/{len(train_loader)} loss={tot/cnt:.5f} "
                      f"l1={tot_l1/cnt:.5f} {el:.0f}s ({el/step:.2f}s/step)", flush=True)
            if args.max_steps and step >= args.max_steps:
                break
        train_loss = tot / max(cnt, 1)
        ep_row = {"epoch": ep, "train_loss": train_loss,
                  "train_l1": tot_l1 / max(cnt, 1),
                  "seconds": round(time.time() - t0, 1), "val": None}
        print(f"[bnfft] epoch {ep}/{args.epochs} loss={train_loss:.5f} "
              f"({time.time()-t0:.0f}s)", flush=True)
        save_branch(args.out_dir / "last_branch.pt", branch, cfg,
                    extra={"epoch": ep, "train_loss": train_loss})

        do_eval = bool(val_pairs) and (ep % args.eval_every == 0 or ep == args.epochs)
        if do_eval:
            ev = eval_pairs(model, args.data, "val", val_pairs, device, tag=f"val-ep{ep}")
            row = {"pooled_sample": ev["pooled_sample"], "groups": ev["groups"],
                   "weighted": ev["weighted"], "n": ev["n"]}
            ep_row["val"] = row
            print(f"[bnfft] ep{ep} val weighted={row['weighted']:.4f} "
                  f"pooled={row['pooled_sample']:.4f} "
                  f"groups={ {k: round(v, 4) for k, v in row['groups'].items()} }", flush=True)
            if row["weighted"] > best_sel + 1e-6:
                best_sel = row["weighted"]
                best_ep = ep
                save_branch(args.out_dir / "best_branch.pt", branch, cfg,
                            extra={"epoch": ep, "val": row})
                res["best"] = {"epoch": ep, "val_weighted": row["weighted"],
                               "val_pooled_sample": row["pooled_sample"],
                               "val_groups": row["groups"]}
                print(f"  -> new best val weighted {best_sel:.4f} (ep{ep})", flush=True)
        res["history"].append(ep_row)
        dump()

    res["learnable"] = bool(best_ep > 0)
    if best_ep == 0:
        res["best"] = {"epoch": 0, "val_weighted": val_base["weighted"] if val_base else None,
                       "note": "no epoch beat step-0 on val (or val skipped)"}
        res["test"] = {"skipped": "no val improvement"}
        res["elapsed_s"] = round(time.time() - t_all, 1)
        dump()
        print(f"[bnfft] no improvement over step-0 on val; learnability FAILED "
              f"({time.time()-t_all:.0f}s)", flush=True)
        return

    # reload best branch and run test
    ck = torch.load(args.out_dir / "best_branch.pt", map_location="cpu", weights_only=False)
    branch.load_state_dict(ck["branch_state"])
    branch.eval()
    model.eval()
    if test_pairs:
        te = eval_pairs(model, args.data, "test", test_pairs, device, tag="test")
        base_ps = None
        if args.base_test_npz and args.base_test_npz.exists():
            bz = np.load(args.base_test_npz, allow_pickle=True)
            names = np.asarray([n for _, n in test_pairs])
            if (bz["names"].shape == names.shape and (bz["names"] == names).all()
                    and "psnr_full_base" in bz.files):
                base_ps = bz["psnr_full_base"].astype(np.float64)
                print("[bnfft] base test psnr loaded from existing npz", flush=True)
        if base_ps is None:
            # temporarily disable branch via the hook output zero
            branch.eval()
            orig = branch.forward
            branch.forward = lambda x: torch.zeros_like(x)
            ob = eval_pairs(model, args.data, "test", test_pairs, device, tag="test-base")
            branch.forward = orig
            base_ps = ob["psnr"].astype(np.float64)
            print("[bnfft] base test psnr freshly evaluated", flush=True)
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
        print(f"[bnfft] TEST(best ep{best_ep}) pooled={te['pooled_sample']:.4f} "
              f"weighted={te['weighted']:.4f} "
              f"groups={ {k: round(v, 4) for k, v in te['groups'].items()} }", flush=True)
        print(f"[bnfft] delta pooled={res['test']['delta_pooled']:+.4f} "
              f"groups={ {k: round(v, 4) for k, v in delta_g.items()} } "
              f"weighted={delta_w:+.4f} gate_pass={res['gate_pass']}", flush=True)
        if args.test_npz:
            np.savez(args.test_npz, names=np.asarray([n for _, n in test_pairs]),
                     groups=grps, psnr=new_ps, base_psnr=base_ps)
            print(f"[bnfft] test npz -> {args.test_npz}", flush=True)
    res["elapsed_s"] = round(time.time() - t_all, 1)
    dump()
    print(f"[bnfft] done in {time.time()-t_all:.0f}s best_ep={best_ep}", flush=True)


if __name__ == "__main__":
    main()
