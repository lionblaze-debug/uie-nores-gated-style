"""Cross-dataset benchmark for the two fixed models (Coral-V7 / Multi-V7).

Protocol is identical for every model and every test set:
  load RGB pair -> optional center crop -> pad to /8 -> forward -> crop back
  -> PSNR / SSIM / LPIPS / E-PSNR / GradSim / UIQM / UCIQE

Metrics come from test_crop_compare_full.py so numbers stay comparable with
the earlier v7 reports.

Usage
  python xbench.py --data /root/autodl-tmp/enhance_dataset --split test \
      --ckpt models/Coral-V7-best.pt --tag Coral-V7 --protocol full \
      --out results
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

# metrics + model live next to the training code
_HERE = Path(__file__).resolve().parent
for _p in (_HERE, Path.cwd(),
           _HERE.parents[1] / "data" / "video131"
           if len(_HERE.parents) > 1 else _HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from train_rgb_v7 import RGBEnhancerV7  # noqa: E402
from test_crop_compare_full import (  # noqa: E402
    calculate_psnr,
    calculate_ssim,
    edge_psnr,
    gradient_similarity,
    uiqm,
    uciqe,
)

# filename prefix -> (group, source label)
SOURCE_MAP = {
    "video": ("coral", "coral"),
    "uieb": ("uieb", "uieb"),
    "euvp_dark": ("euvp", "euvp-dark"),
    "euvp_in": ("euvp", "euvp-imagenet"),
    "euvp_sc": ("euvp", "euvp-scenes"),
    "euvp_test": ("euvp", "euvp-testsamples"),
}

FIELDS = [
    "group", "source", "name",
    "psnr", "ssim", "lpips", "edge_psnr", "grad_sim",
    "uiqm", "uciqe", "uiqm_in", "uciqe_in",
    "psnr_in", "ssim_in", "w", "h",
    # failure-mode proxies (exp 0.3)
    "de_ab", "chroma_ratio", "contrast_ratio", "dark_grad", "clip_hi",
]

LOCAL_KEYS = ("de_ab", "chroma_ratio", "contrast_ratio", "dark_grad", "clip_hi")


def failure_proxies(pred_np: np.ndarray, tgt_np: np.ndarray) -> dict:
    """Five computable proxies matching the error taxonomy in the plan.

    de_ab           mean CIE76 colour distance      -> colour restoration error
    chroma_ratio    mean chroma(pred)/chroma(tgt)   -> >1 means over-saturation
    contrast_ratio  std(L_pred)/std(L_tgt)          -> <1 means low contrast
    dark_grad       grad(pred)/grad(tgt) on dark    -> <1 means dark detail lost
    clip_hi         fraction of pixels hitting 255  -> local blow-out
    """
    import cv2

    p8 = np.clip(pred_np * 255.0, 0, 255).astype(np.uint8)
    t8 = np.clip(tgt_np * 255.0, 0, 255).astype(np.uint8)
    pl = cv2.cvtColor(p8, cv2.COLOR_RGB2LAB).astype(np.float32)
    tl = cv2.cvtColor(t8, cv2.COLOR_RGB2LAB).astype(np.float32)

    # standard CIE76: L in 0..100, a/b centred at 0
    dl = (pl[..., 0] - tl[..., 0]) * (100.0 / 255.0)
    da = pl[..., 1] - tl[..., 1]
    db = pl[..., 2] - tl[..., 2]
    de_ab = float(np.mean(np.sqrt(dl * dl + da * da + db * db)))

    def chroma(lab):
        a, b = lab[..., 1] - 128.0, lab[..., 2] - 128.0
        return np.sqrt(a * a + b * b)

    cp, ct = chroma(pl), chroma(tl)
    chroma_ratio = float(cp.mean() / max(ct.mean(), 1e-6))

    lp, lt = pl[..., 0] / 255.0, tl[..., 0] / 255.0
    contrast_ratio = float(lp.std() / max(lt.std(), 1e-6))

    def grad(x):
        gx = cv2.Sobel(x.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(x.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
        return np.sqrt(gx * gx + gy * gy)

    dark = lt < 0.20
    if int(dark.sum()) > 200:
        dark_grad = float(grad(lp)[dark].mean() / max(grad(lt)[dark].mean(), 1e-6))
    else:
        dark_grad = float("nan")

    clip_hi = float((pred_np >= 0.995).any(axis=-1).mean())
    return dict(de_ab=de_ab, chroma_ratio=chroma_ratio,
                contrast_ratio=contrast_ratio, dark_grad=dark_grad,
                clip_hi=clip_hi)


def parse_name(fname: str) -> tuple[str, str, str]:
    stem = Path(fname).stem
    if "__" in stem:
        prefix, rest = stem.split("__", 1)
    else:
        prefix, rest = "unknown", stem
    group, source = SOURCE_MAP.get(prefix, ("other", prefix))
    return group, source, rest


def fdfef_state_to_bands(state):
    """Old FDFEF (one shared amp/phase gate) -> three-band copies.

    Every band copy receives the original weights; since the three smooth radial
    masks sum to 1, the converted module computes exactly the original function
    at step 0 and the copies can then specialise per frequency band.
    """
    def _clone(v):
        return v.clone() if hasattr(v, "clone") else v

    new = {}
    for k, v in state.items():
        if ".fdfef.amp_conv." in k:
            prefix, rest = k.split(".fdfef.amp_conv.", 1)
            for b in range(3):
                new[f"{prefix}.fdfef.band_amp.{b}.{rest}"] = _clone(v)
        elif ".fdfef.phase_conv." in k:
            prefix, rest = k.split(".fdfef.phase_conv.", 1)
            for b in range(3):
                new[f"{prefix}.fdfef.band_phase.{b}.{rest}"] = _clone(v)
        else:
            new[k] = v
    return new


def load_model(ckpt_path: Path, device: torch.device,
               convert_fdfef_bands: bool = False):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    meta = {k: ck.get(k) for k in
            ("epoch", "val_loss", "train_loss", "wide", "deep",
             "perceptual", "fdfef", "ssm", "ssm_d_state", "ssm_expand",
             "ssm_bidirectional", "fdfef_bands", "fdfef_band_edges",
             "fdfef_band_width")} if isinstance(ck, dict) else {}

    band_mode = bool(ck.get("fdfef_bands", False)) if isinstance(ck, dict) else False
    if convert_fdfef_bands and not band_mode and isinstance(state, dict) and any(
            (".fdfef.amp_conv." in k or ".fdfef.phase_conv." in k) for k in state):
        state = fdfef_state_to_bands(state)
        band_mode = True
        print("[model] converted FDFEF -> 3-band copies (step-0 equivalent)", flush=True)
    kwargs = dict(
        wide=bool(meta.get("wide", True)),
        deep=bool(meta.get("deep", True)),
        use_fdfef=bool(meta.get("fdfef", True)),
        use_ssm=bool(meta.get("ssm", True)),
        ssm_d_state=int(meta.get("ssm_d_state") or 16),
        ssm_expand=int(meta.get("ssm_expand") or 2),
        ssm_bidirectional=bool(meta.get("ssm_bidirectional", True)),
        fdfef_bands=band_mode,
        fdfef_band_edges=tuple(meta.get("fdfef_band_edges") or (0.25, 0.55)),
        fdfef_band_width=float(meta.get("fdfef_band_width") or 0.06),
    )
    model = RGBEnhancerV7(**kwargs)
    domains = None
    if any(k.startswith("net.") for k in state):
        # stage-3 conditioned checkpoint: wrap so the affine is applied
        from train_enh_gpu import (AdaptiveAffine, DomainAffine, FineSSMLite,
                                   PhysLite, ReqAffine, SDRLite)
        mode = (ck.get("film_mode") if isinstance(ck, dict) else None) or (
            "adaptive" if any(k.startswith("mlp.") for k in state) else "domain")
        if mode == "sdr":
            wrapped = SDRLite(model, dim=int(ck.get("req_dim") or 7),
                              use_stats=bool(ck.get("req_use_stats", True)),
                              use_film=bool(ck.get("sdr_film", True)),
                              use_low=bool(ck.get("sdr_low", True)),
                              use_local=bool(ck.get("sdr_local", False)),
                              use_local_auto=bool(ck.get("sdr_local_auto", False)),
                              use_scene=bool(ck.get("sdr_scene", False)))
            wrapped.load_state_dict(state, strict=True)
            if ck.get("req_mu") is not None:
                wrapped.set_req_stats(ck["req_mu"], ck["req_sd"])
            meta["film"] = True
            meta["film_mode"] = "sdr"
            meta["sdr_local"] = bool(wrapped.use_local)
            meta["sdr_local_auto"] = bool(getattr(wrapped, "use_local_auto", False))
            print(f"[model] SDR-lite: FiLM={wrapped.use_film} low-res={wrapped.use_low} "
                  f"local={wrapped.use_local} local_auto={meta['sdr_local_auto']} "
                  f"scene={wrapped.use_scene} z_r(dim={wrapped.dim})")
        elif mode == "req":
            wrapped = ReqAffine(model, dim=int(ck.get("req_dim") or 7),
                                use_stats=bool(ck.get("req_use_stats", True)))
            wrapped.load_state_dict(state, strict=True)
            if ck.get("req_mu") is not None:
                wrapped.set_req_stats(ck["req_mu"], ck["req_sd"])
            meta["film"] = True
            meta["film_mode"] = "req"
            print("[model] requirement film: 12 colour params predicted from z_r "
                  f"(dim={wrapped.dim}, stats={wrapped.use_stats})")
        elif mode == "finessm":
            wrapped = FineSSMLite(
                model, ch=int(ck.get("finessm_ch") or 48),
                grid=int(ck.get("finessm_grid") or 16),
                d_state=int(ck.get("finessm_d_state") or 16),
                expand=int(ck.get("finessm_expand") or 1),
                use_res=bool(ck.get("finessm_res", True)),
                use_deg=bool(ck.get("finessm_deg", True)),
                use_full=bool(ck.get("finessm_full", True)),
                use_dcn=bool(ck.get("finessm_dcn", False)),
                use_freq=bool(ck.get("finessm_freq", False)),
                use_gate=bool(ck.get("finessm_gate", False)),
                use_fadapter=bool(ck.get("finessm_fadapter", False)),
                fadapter_ctrl=bool(ck.get("finessm_fadapter_ctrl", False)),
                fadapter_spatial=bool(ck.get("finessm_fadapter_spatial", False)),
                use_hybrid=bool(ck.get("finessm_hybrid", False)),
                hybrid_mode=str(ck.get("finessm_hybrid_mode") or "seq"),
                use_dcnres=bool(ck.get("finessm_dcnres", False)))
            wrapped.load_state_dict(state, strict=True)
            meta["film"] = True
            meta["film_mode"] = "finessm"
            colour_op = ("deformable_conv3x3" if wrapped.use_dcn else
                         f"hybrid(3x3+dcn,{wrapped.hybrid_mode})" if wrapped.use_hybrid else
                         "full3x3" if wrapped.use_full else "diag")
            print(f"[model] FineSSM head ch={wrapped.ch} grid={wrapped.grid} "
                  f"state={ck.get('finessm_d_state')} expand={ck.get('finessm_expand')} "
                  f"residual={wrapped.use_res} deg={wrapped.use_deg} "
                  f"colour_op={colour_op} "
                  f"freq={wrapped.use_freq} gate={wrapped.use_gate} "
                  f"fadapter={'ctrl' if wrapped.fadapter_ctrl else wrapped.use_fadapter}"
                  f"{' spatial' if wrapped.fadapter_spatial else ''} "
                  f"dcnres={'on' if wrapped.use_dcnres else 'off'} "
                  f"(inference returns J only)")
        elif mode == "phys":
            wrapped = PhysLite(model, ch=int(ck.get("phys_ch") or 24),
                               t_lo=float(ck.get("phys_tmin") or 0.1),
                               a_learn=bool(ck.get("phys_a_learn")),
                               perpix=bool(ck.get("phys_perpix")))
            wrapped.load_state_dict(state, strict=True)
            meta["film"] = True
            meta["film_mode"] = "phys"
            print(f"[model] physical head ch={ck.get('phys_ch')} "
                  f"t_min={ck.get('phys_tmin')} rec_w={ck.get('phys_rec_weight')} "
                  f"A={'learned' if ck.get('phys_a_learn') else 'fixed'} "
                  f"t={'perpix' if ck.get('phys_perpix') else 'global+resid'} "
                  f"(inference returns J only)")
        elif mode in ("adaptive", "fixed"):
            wrapped = AdaptiveAffine(model)
            wrapped.load_state_dict(state, strict=True)
            meta["film"] = True
            meta["film_mode"] = mode
            if mode == "fixed":
                # trained with constant statistics: reproduce that at inference
                import train_enh_gpu as _tg
                _f = torch.tensor([0.42, 0.11, 0.16], device=device)
                _tg.image_stats = lambda x, _f=_f: _f.unsqueeze(0).expand(
                    x.shape[0], -1).to(dtype=x.dtype)
                print("[model] fixed-stat affine: one global 12-parameter colour transform")
            else:
                print("[model] adaptive film: affine predicted from image stats, "
                      "no domain label required")
        else:
            domains = list(ck.get("domains") or [])
            wrapped = DomainAffine(model, len(domains))
            wrapped.load_state_dict(state, strict=True)
            meta["film"] = True
            meta["film_mode"] = "domain"
            print(f"[model] domain film, {len(domains)} domains {domains}")
        model = wrapped
    else:
        model.load_state_dict(state, strict=True)
    n_param = sum(v.numel() for v in state.values())
    return model.to(device).eval(), meta, kwargs, n_param, domains


def to_np(img: Image.Image) -> np.ndarray:
    return np.asarray(img, dtype=np.float32) / 255.0


def to_tensor(arr: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(arr.transpose(2, 0, 1).copy())


def prepare(inp: Path, tgt: Path, protocol: str, crop: int):
    a = Image.open(inp).convert("RGB")
    b = Image.open(tgt).convert("RGB")
    if a.size != b.size:
        b = b.resize(a.size, Image.BICUBIC)
    if protocol == "crop":
        w, h = a.size
        c = min(crop, w, h)
        left, top = (w - c) // 2, (h - c) // 2
        box = (left, top, left + c, top + c)
        a, b = a.crop(box), b.crop(box)
    return to_np(a), to_np(b)


def pad_to(arr: np.ndarray, m: int = 8) -> np.ndarray:
    h, w = arr.shape[:2]
    ph, pw = (-h) % m, (-w) % m
    if ph or pw:
        arr = np.pad(arr, ((0, ph), (0, pw), (0, 0)), mode="edge")
    return arr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--protocol", choices=["full", "crop"], default="full")
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--groups", default="coral,euvp,uieb")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--identity", action="store_true",
                    help="only report input-vs-target (no model)")
    ap.add_argument("--film-dom-mode", default="true",
                    choices=["true", "wrong", "zero"],
                    help="for domain-conditioned checkpoints: use the real domain id, "
                         "a deliberately wrong one, or always 0. 'wrong' probes how much "
                         "the model depends on knowing the domain at inference time.")
    ap.add_argument("--film-fixed-stats", action="store_true",
                    help="ablation for --auto-film: feed constant statistics instead of "
                         "per-image ones, turning the adaptive affine into one fixed "
                         "global colour transform. Isolates how much of the gain is "
                         "conditioning versus a plain global correction.")
    ap.add_argument("--req-npz", type=Path, default=None,
                    help="requirement database for --split; required by requirement-film "
                         "checkpoints")
    ap.add_argument("--lpips-net", default="alex", choices=["alex", "vgg", "squeeze"],
                    help="LPIPS backbone; 'vgg' works offline if vgg16 is cached")
    ap.add_argument("--dump-dir", type=Path, default=None,
                    help="save predictions as jpg here (for failure montages)")
    ap.add_argument("--dump-groups", default="coral,uieb")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    want = {g.strip() for g in args.groups.split(",") if g.strip()}
    dump_groups = {g.strip() for g in args.dump_groups.split(",") if g.strip()}

    inp_dir = args.data / args.split / "input"
    tgt_dir = args.data / args.split / "target"
    files = sorted(p.name for p in inp_dir.iterdir() if p.is_file())
    rows_meta = []
    for f in files:
        g, s, n = parse_name(f)
        if g in want:
            rows_meta.append((g, s, f))
    if args.limit:
        rows_meta = rows_meta[:args.limit]
    if not rows_meta:
        raise SystemExit(f"no files matched groups {want} under {inp_dir}")

    req_table = None
    map_table = None
    if args.req_npz is not None:
        _d = np.load(args.req_npz, allow_pickle=True)
        req_table = {str(n): z.astype("float32") for n, z in zip(_d["names"], _d["z"])}
        print(f"[req] {len(req_table)} requirement vectors from {args.req_npz}")
        if "maps" in _d.files:
            map_table = {str(n): m.astype("float32") for n, m in zip(_d["names"], _d["maps"])}
            print(f"[req] {len(map_table)} spatial requirement maps")

    lpips_fn = None
    if not args.identity:
        import lpips
        lpips_fn = lpips.LPIPS(net=args.lpips_net).to(device).eval()
        model, meta, kwargs, n_param, film_domains = load_model(args.ckpt, device)
        print(f"[model] {args.tag} params={n_param/1e6:.3f}M kwargs={kwargs}")
        if args.film_fixed_stats:
            import train_enh_gpu as _tg
            fixed = torch.tensor([0.42, 0.11, 0.16], device=device)

            def _const_stats(x, _f=fixed):
                return _f.unsqueeze(0).expand(x.shape[0], -1)

            _tg.image_stats = _const_stats
            print("[ablation] statistics pinned to (0.42, 0.11, 0.16): the affine is "
                  "now a single global transform")
    else:
        model, meta, n_param, film_domains = None, {}, 0, None
        print(f"[identity] input -> target baseline on {len(rows_meta)} pairs")

    print(f"[data] {args.split}: {len(rows_meta)} pairs, protocol={args.protocol}"
          f"{'/'+str(args.crop) if args.protocol=='crop' else ''}")

    args.out.mkdir(parents=True, exist_ok=True)
    csv_path = args.out / f"{args.tag}__{args.protocol}.csv"
    writer = csv.DictWriter(open(csv_path, "w", newline="", encoding="utf-8"), fieldnames=FIELDS)
    writer.writeheader()

    t0 = time.time()
    sums: dict[str, dict[str, float]] = {}
    with torch.inference_mode():
        for i, (group, source, fname) in enumerate(rows_meta, 1):
            a_np, b_np = prepare(inp_dir / fname, tgt_dir / fname, args.protocol, args.crop)
            h, w = a_np.shape[:2]
            a_p, b_p = pad_to(a_np), pad_to(b_np)
            tgt = to_tensor(b_p).unsqueeze(0).to(device)

            if model is None:
                pred = to_tensor(a_p).unsqueeze(0).to(device)
            elif meta.get("film_mode") in ("req", "sdr"):
                z = torch.from_numpy(req_table[fname]).unsqueeze(0).to(device)
                x_in = to_tensor(a_p).unsqueeze(0).to(device)
                if meta.get("sdr_local"):
                    if meta.get("sdr_local_auto"):
                        # the branch predicts its own repair map from the input
                        pred = model(x_in, z).clamp(0.0, 1.0)
                    elif map_table is None or fname not in map_table:
                        raise SystemExit("this checkpoint needs --req-npz with a 'maps' entry")
                    else:
                        m = torch.from_numpy(map_table[fname]).unsqueeze(0).to(device)
                        pred = model(x_in, z, m).clamp(0.0, 1.0)
                else:
                    pred = model(x_in, z).clamp(0.0, 1.0)
            elif film_domains is not None:
                prefix = fname.split("__", 1)[0]
                di = film_domains.index(prefix) if prefix in film_domains else 0
                # robustness probe: how much does the model lean on the domain id?
                if args.film_dom_mode == "wrong":
                    di = (di + 1) % len(film_domains)
                elif args.film_dom_mode == "zero":
                    di = 0
                dom = torch.tensor([di], device=device)
                pred = model(to_tensor(a_p).unsqueeze(0).to(device), dom).clamp(0.0, 1.0)
            else:
                pred = model(to_tensor(a_p).unsqueeze(0).to(device)).clamp(0.0, 1.0)

            pred_c = pred[:, :, :h, :w]
            tgt_c = tgt[:, :, :h, :w]

            out_np = pred_c[0].permute(1, 2, 0).cpu().numpy()
            rec = {
                "group": group, "source": source, "name": fname,
                "psnr": calculate_psnr(pred_c, tgt_c),
                "ssim": calculate_ssim(pred_c, tgt_c),
                "edge_psnr": edge_psnr(pred_c, tgt_c),
                "grad_sim": gradient_similarity(pred_c, tgt_c),
                "uiqm": uiqm(out_np),
                "uciqe": uciqe(out_np),
                "uiqm_in": uiqm(a_np),
                "uciqe_in": uciqe(a_np),
                "psnr_in": calculate_psnr(to_tensor(a_np).unsqueeze(0).to(device),
                                          to_tensor(b_np).unsqueeze(0).to(device)),
                "ssim_in": calculate_ssim(to_tensor(a_np).unsqueeze(0).to(device),
                                          to_tensor(b_np).unsqueeze(0).to(device)),
                "w": w, "h": h,
            }
            rec.update(failure_proxies(out_np, b_np))
            if lpips_fn is not None:
                rec["lpips"] = lpips_fn(pred_c * 2 - 1, tgt_c * 2 - 1).item()
            else:
                rec["lpips"] = float("nan")

            writer.writerow(rec)
            if args.dump_dir and group in dump_groups:
                dd = args.dump_dir / args.tag
                dd.mkdir(parents=True, exist_ok=True)
                Image.fromarray((out_np * 255.0).clip(0, 255).astype(np.uint8)).save(
                    dd / f"{Path(fname).stem}.jpg", quality=92)
            gs = sums.setdefault(group, {"_n": 0, "_cnt": {}})
            gs["_n"] += 1
            for k in ("psnr", "ssim", "lpips", "edge_psnr", "grad_sim",
                      "uiqm", "uciqe", "uiqm_in", "uciqe_in", "psnr_in",
                      "ssim_in") + LOCAL_KEYS:
                if rec[k] == rec[k]:  # skip NaN (e.g. dark_grad with no dark region)
                    gs[k] = gs.get(k, 0.0) + rec[k]
                    gs["_cnt"][k] = gs["_cnt"].get(k, 0) + 1

            if i % 50 == 0:
                el = time.time() - t0
                print(f"  [{i}/{len(rows_meta)}] {el:.0f}s "
                      f"({el/i:.3f}s/img) eta {el/i*(len(rows_meta)-i):.0f}s")

    elapsed = time.time() - t0
    summary = {}
    for g, d in sums.items():
        n = d["_n"]
        cnt = d["_cnt"]
        summary[g] = {k: v / cnt[k] for k, v in d.items() if k not in ("_n", "_cnt")}
        summary[g]["n"] = n
    summary["_meta"] = {
        "tag": args.tag, "split": args.split, "protocol": args.protocol,
        "crop": args.crop if args.protocol == "crop" else None,
        "params_m": n_param / 1e6, "seconds": round(elapsed, 1),
        "n_total": len(rows_meta), "ckpt": str(args.ckpt), "ckpt_meta": meta,
        "lpips_net": None if args.identity else args.lpips_net,
    }
    json_path = args.out / f"{args.tag}__{args.protocol}.json"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n[tag] {args.tag}  ({elapsed:.0f}s, {elapsed/len(rows_meta):.3f}s/img)")
    hdr = f"{'group':<7s} {'n':>5s} {'PSNR':>7s} {'SSIM':>7s} {'LPIPS':>7s} " \
          f"{'E-PSNR':>7s} {'GradSim':>7s} {'UIQM':>7s} {'UCIQE':>7s}"
    print(hdr)
    print("-" * len(hdr))
    for g in ("coral", "euvp", "uieb", "other"):
        if g in summary:
            s = summary[g]
            print(f"{g:<7s} {s['n']:>5d} {s['psnr']:>7.3f} {s['ssim']:>7.4f} "
                  f"{s['lpips']:>7.4f} {s['edge_psnr']:>7.3f} {s['grad_sim']:>7.4f} "
                  f"{s['uiqm']:>7.4f} {s['uciqe']:>7.4f}")
    alln = sum(s["n"] for g, s in summary.items() if g != "_meta")
    for k in ("psnr", "ssim", "lpips", "edge_psnr", "grad_sim", "uiqm",
              "uciqe") + LOCAL_KEYS:
        summary.setdefault("ALL", {})[k] = sum(
            s[k] * s["n"] for g, s in summary.items() if g not in ("_meta", "ALL")) / alln
    summary["ALL"]["n"] = alln
    s = summary["ALL"]
    print(f"{'ALL':<7s} {s['n']:>5d} {s['psnr']:>7.3f} {s['ssim']:>7.4f} "
          f"{s['lpips']:>7.4f} {s['edge_psnr']:>7.3f} {s['grad_sim']:>7.4f} "
          f"{s['uiqm']:>7.4f} {s['uciqe']:>7.4f}")
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[saved] {csv_path}\n[saved] {json_path}")


if __name__ == "__main__":
    main()
