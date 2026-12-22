"""P13 step3: joint fine-tune of the last decoder block + style head.

Freezes the NORES encoder, decoder dec2, SSM and FineSSM colour branch; trains
  * net.dec1 + net.out (last decoder block/output conv) at low lr, and
  * the existing style affine MLP (initialised from the protected `neg` head),
jointly on the probe-train image selection with L1 + 0.1*grad on the styled
output.  An anchor term keeps the fine-tuned base output close to the frozen
NORES output (L1, weight --anchor), preventing regression on closed-gate images.

Test eval recomputes y0 + global features with the jointly trained model and
applies the style head only where the D6 domain gate opens (pdom >= tau),
reporting base-only and gated-style PSNR (pooled + per group).  PSNR only.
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
from PIL import Image
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parents[1] / "data" / "video131", HERE.parents[1] / "scripts"):
    if str(_p) not in sys.path and Path(_p).exists():
        sys.path.insert(0, str(_p))

import xbench  # noqa: E402
from probe_affine_ceiling import psnr_per_image  # noqa: E402
from probe_gated_style import GatedStyleHead, apply_style, features_and_y0  # noqa: E402
from train_rgb_v7 import gradient_loss  # noqa: E402


def select_probe_train(data_root: Path, n_train_euvp: int = 1600, seed: int = 42):
    train = data_root / "train" / "input"
    names = sorted(p.name for p in train.iterdir() if p.is_file())
    by = {"coral": [], "uieb": [], "euvp": []}
    for nm in names:
        pre = nm.split("__", 1)[0]
        if pre.startswith("video"):
            by["coral"].append(nm)
        elif pre.startswith("uieb"):
            by["uieb"].append(nm)
        elif pre.startswith("euvp"):
            by["euvp"].append(nm)
    rng = np.random.default_rng(seed)
    euvp = list(by["euvp"])
    if len(euvp) > n_train_euvp:
        sel = sorted(rng.choice(len(euvp), n_train_euvp, replace=False))
        euvp = [euvp[j] for j in sel]
    return by["coral"] + by["uieb"] + euvp


class NamedCropPairs(Dataset):
    def __init__(self, root: Path, names, crop: int = 256, augment: bool = True, seed: int = 42):
        self.root = root / "train"
        self.names = list(names)
        self.crop = crop
        self.augment = augment
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        nm = self.names[i]
        lq = np.asarray(Image.open(self.root / "input" / nm).convert("RGB"))
        gt = np.asarray(Image.open(self.root / "target" / nm).convert("RGB"))
        h, w = lq.shape[:2]
        ch = min(self.crop, h, w) if not self.augment else self.crop
        if h < ch or w < ch:
            s = ch / min(h, w)
            nw, nh = max(ch, int(round(w * s))), max(ch, int(round(h * s)))
            lq = np.asarray(Image.fromarray(lq).resize((nw, nh), Image.BICUBIC))
            gt = np.asarray(Image.fromarray(gt).resize((nw, nh), Image.BICUBIC))
            h, w = lq.shape[:2]
        rng = np.random.default_rng((self.seed + i * 9973) % (2 ** 31 - 1)) if not self.augment else self.rng
        if self.augment:
            y = int(rng.integers(0, h - ch + 1)); x = int(rng.integers(0, w - ch + 1))
        else:
            y = (h - ch) // 2; x = (w - ch) // 2
        lq_c, gt_c = lq[y:y + ch, x:x + ch], gt[y:y + ch, x:x + ch]
        if self.augment:
            if rng.random() < 0.5:
                lq_c, gt_c = lq_c[:, ::-1], gt_c[:, ::-1]
            if rng.random() < 0.5:
                lq_c, gt_c = lq_c[::-1], gt_c[::-1]
            k = int(rng.integers(4))
            if k:
                lq_c, gt_c = np.rot90(lq_c, k), np.rot90(gt_c, k)
        lq_c = np.ascontiguousarray(lq_c).transpose(2, 0, 1).astype(np.float32) / 255.0
        gt_c = np.ascontiguousarray(gt_c).transpose(2, 0, 1).astype(np.float32) / 255.0
        return torch.from_numpy(lq_c), torch.from_numpy(gt_c)


def load_style_head(path: Path, name: str, d_in: int, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck[name] if name in ck else ck.get("neg")
    h = GatedStyleHead(d_in, hid=256, use_gate=False)
    h.load_state_dict(sd)
    return h.to(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--style_ckpt", type=Path, required=True)
    ap.add_argument("--style_name", default="neg")
    ap.add_argument("--norm_ckpt", type=Path, required=True,
                    help="checkpoint with xm/xs (e.g. d5_nores_heads.pt)")
    ap.add_argument("--d6_npz", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--out_json", type=Path, required=True)
    ap.add_argument("--npz", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--lr-dec", type=float, default=2e-5)
    ap.add_argument("--lr-style", type=float, default=1e-4)
    ap.add_argument("--anchor", type=float, default=0.2)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tau", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--skip-test", action="store_true")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    t0 = time.time(); args.out_dir.mkdir(parents=True, exist_ok=True)

    model, meta, kwargs, n_param, _ = xbench.load_model(args.ckpt, device)
    old_model, _, _, _, _ = xbench.load_model(args.ckpt, device)
    old_model.eval()
    for p in old_model.parameters():
        p.requires_grad_(False)

    d_in = 678
    style = load_style_head(args.style_ckpt, args.style_name, d_in, device)
    nc = torch.load(args.norm_ckpt, map_location="cpu", weights_only=False)
    xm = torch.tensor(np.asarray(nc["xm"], dtype=np.float32), device=device)
    xs = torch.tensor(np.asarray(nc["xs"], dtype=np.float32), device=device)
    print(f"[p13] model {n_param/1e6:.3f}M + style head loaded ({time.time()-t0:.0f}s)", flush=True)

    for p in model.parameters():
        p.requires_grad_(False)
    train_names = []
    dec_params = []
    for name, p in model.named_parameters():
        if name.startswith("net.dec1.") or name.startswith("net.out."):
            p.requires_grad_(True); dec_params.append(p); train_names.append(name)
    style_params = [p for p in style.parameters() if p.requires_grad]
    n_dec = sum(p.numel() for p in dec_params); n_sty = sum(p.numel() for p in style_params)
    print(f"[p13] trainable dec1+out={n_dec/1e3:.1f}K ({len(dec_params)} tensors), style={n_sty/1e3:.1f}K", flush=True)

    names = select_probe_train(args.data, 1600, 42)
    print(f"[p13] probe-train images={len(names)}", flush=True)
    ds = NamedCropPairs(args.data, names, crop=args.crop, augment=True, seed=args.seed)
    pin = device.type == "cuda"
    loader = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                        drop_last=True, pin_memory=pin, persistent_workers=args.workers > 0,
                        prefetch_factor=4 if args.workers > 0 else None,
                        multiprocessing_context="spawn" if args.workers > 0 else None)

    opt = torch.optim.AdamW([
        {"params": dec_params, "lr": args.lr_dec},
        {"params": style_params, "lr": args.lr_style},
    ], weight_decay=1e-4)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    except AttributeError:
        scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    hist = []
    for ep in range(1, args.epochs + 1):
        model.train(); style.train(); old_model.eval()
        te = time.time(); tot = tot_st = tot_anc = cnt = 0.0
        for step, batch in enumerate(loader, 1):
            rgb = batch[0].to(device, non_blocking=True)
            tgt = batch[1].to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                feats, y0 = features_and_y0(model, rgb)
                feats = feats.detach()
                raw = style.style((feats - xm) / xs)
                final = apply_style(y0.float(), raw, None)
                loss_style = F.l1_loss(final, tgt) + 0.1 * gradient_loss(final, tgt)
                with torch.no_grad():
                    y0_old = old_model(rgb).float()
                loss_anchor = F.l1_loss(y0.float(), y0_old)
                loss = loss_style + args.anchor * loss_anchor
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(dec_params + style_params, 1.0)
            scaler.step(opt); scaler.update()
            b = rgb.size(0); cnt += b
            tot += float(loss.item()) * b; tot_st += float(loss_style.item()) * b
            tot_anc += float(loss_anchor.item()) * b
            if step % 50 == 0:
                el = time.time() - te
                print(f"  [ep{ep}] {step}/{len(loader)} loss={tot/cnt:.4f} style={tot_st/cnt:.4f} "
                      f"anchor={tot_anc/cnt:.5f} {el:.0f}s ({el/step:.2f}s/step)", flush=True)
            if args.max_steps and step >= args.max_steps:
                break
        hist.append({"epoch": ep, "loss": tot / cnt, "style": tot_st / cnt, "anchor": tot_anc / cnt})
        print(f"[p13] epoch {ep} loss={tot/cnt:.4f} style={tot_st/cnt:.4f} "
              f"anchor={tot_anc/cnt:.5f} ({time.time()-te:.0f}s)", flush=True)
        torch.save({"model": model.state_dict(), "style": style.state_dict()},
                   args.out_dir / f"ep{ep}.pt")
        ck2 = dict(ck); ck2["model"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        ck2["epoch"] = int(ck.get("epoch", 0)) + ep
        ck2["joint_finetune"] = {"from": str(args.ckpt), "style_from": str(args.style_ckpt),
                                 "lr_dec": args.lr_dec, "lr_style": args.lr_style,
                                 "anchor": args.anchor, "epoch": ep}
        torch.save(ck2, args.out_dir / f"best_base_ep{ep}.pt")
        torch.save(style.state_dict(), args.out_dir / f"style_ep{ep}.pt")

    if args.skip_test:
        print("[p13] skip test"); return
    # ---------------- test evaluation (PSNR only) ----------------
    z6 = np.load(args.d6_npz, allow_pickle=True)
    pdom = z6["pdom"].astype(np.float32)
    names_te = [str(n) for n in z6["names"]]
    grp = z6["groups"].astype(str)
    assert len(pdom) == len(names_te)

    model.eval(); style.eval()
    base_ps = np.zeros(len(names_te)); gated_ps = np.zeros(len(names_te)); ungated_ps = np.zeros(len(names_te))
    open_n = 0
    tr = time.time()
    with torch.inference_mode():
        for i, fname in enumerate(names_te):
            a_np, b_np = xbench.prepare(args.data / "test/input" / fname,
                                        args.data / "test/target" / fname, "full", 256)
            h, w = a_np.shape[:2]
            x = xbench.to_tensor(xbench.pad_to(a_np)).unsqueeze(0).to(device)
            gt = xbench.to_tensor(xbench.pad_to(b_np)).unsqueeze(0).to(device)
            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                feats, y0 = features_and_y0(model, x)
            y0c = y0.float().clamp(0, 1)
            gtc = gt.float()[:, :, :h, :w]
            base_ps[i] = float(psnr_per_image(y0c[:, :, :h, :w], gtc)[0])
            raw = style.style((feats.float() - xm) / xs)
            final = apply_style(y0c.float(), raw.float(), None)
            ungated_ps[i] = float(psnr_per_image(final[:, :, :h, :w], gtc)[0])
            if pdom[i] >= args.tau:
                gated_ps[i] = ungated_ps[i]; open_n += 1
            else:
                gated_ps[i] = base_ps[i]
            if (i + 1) % 50 == 0:
                el = time.time() - tr
                print(f"  [test {i+1}/{len(names_te)}] {el:.0f}s eta {el/(i+1)*(len(names_te)-i-1):.0f}s", flush=True)

    def summ(ps):
        return {"pooled": float(ps.mean()),
                "groups": {g: float(ps[grp == g].mean()) for g in ("coral", "uieb", "euvp")}}
    res = {"tag": "p13_joint", "n": len(names_te), "open": open_n, "tau": args.tau,
           "base": summ(base_ps), "ungated": summ(ungated_ps), "gated": summ(gated_ps),
           "history": hist, "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}}
    print(f"[p13] TEST base={res['base']['pooled']:.4f} {res['base']['groups']}", flush=True)
    print(f"[p13] TEST ungated={res['ungated']['pooled']:.4f} {res['ungated']['groups']}", flush=True)
    print(f"[p13] TEST gated={res['gated']['pooled']:.4f} {res['gated']['groups']}", flush=True)
    args.out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    if args.npz:
        np.savez_compressed(args.npz, names=np.array(names_te), groups=grp, pdom=pdom,
                            base=base_ps, ungated=ungated_ps, gated=gated_ps)
    print(f"[p13] done {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
