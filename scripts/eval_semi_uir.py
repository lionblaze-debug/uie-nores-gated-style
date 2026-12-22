"""Stage 0 (same-capacity control): evaluate Semi-UIR (CVPR 2023, 1.68M) official
checkpoint on our 1,352-pair full-resolution protocol.

No training. Official inference = AIMnet(x, la) with la the classical illumination
map from estimate_illumination.luminance_estimation (multi-scale Gaussian, no
extra weights), 1 stochastic-free forward pass (AIMnet is deterministic at eval),
output clamped to [0, 1].

The official repo imports mmcv.ops.modulated_deform_conv2d only for the
deformable offset in IGM (groups=1, deform_groups=1, kernel 3, pad 1). We shim it
with torchvision.ops.deform_conv2d (same offset/mask layout) so no mmcv install is
needed on the cluster.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parents[1] / "data" / "video131"):
    if str(_p) not in sys.path and Path(_p).exists():
        sys.path.insert(0, str(_p))

UIR_DIR = HERE / "external" / "uie_baselines" / "Semi-UIR"
GROUPS = ("coral", "uieb", "euvp")
GROUPS_W = {"coral": 74.0, "uieb": 89.0, "euvp": 1189.0}
METRICS = ["psnr", "ssim", "lpips", "edge_psnr", "grad_sim", "uiqm", "uciqe"]


def install_mmcv_shim() -> None:
    if "mmcv.ops" in sys.modules:
        return
    import torchvision

    def modulated_deform_conv2d(input, offset, mask, weight, bias=None, stride=1,
                                padding=0, dilation=1, groups=1, deform_groups=1):
        assert groups == 1 and deform_groups == 1, "shim only covers groups=1"
        if isinstance(stride, int):
            stride = (stride, stride)
        if isinstance(padding, int):
            padding = (padding, padding)
        if isinstance(dilation, int):
            dilation = (dilation, dilation)
        return torchvision.ops.deform_conv2d(
            input.contiguous(), offset.contiguous(), weight, bias=bias,
            stride=stride, padding=padding, dilation=dilation,
            mask=mask.contiguous(),
        )

    mm = types.ModuleType("mmcv")
    ops = types.ModuleType("mmcv.ops")
    ops.modulated_deform_conv2d = modulated_deform_conv2d
    mm.ops = ops
    sys.modules["mmcv"] = mm
    sys.modules["mmcv.ops"] = ops


def install_utils_stub() -> None:
    """Semi-UIR's utils.py imports skimage (absent in the cluster venv) but model.py
    only needs the basic names re-exported by `from utils import *`."""
    if "utils" in sys.modules:
        return
    import math

    import torch.nn as nn
    u = types.ModuleType("utils")
    u.nn = nn
    u.torch = torch
    u.F = F
    u.math = math
    u.np = np
    sys.modules["utils"] = u


def patch_attention_mem_efficient(chunk_k: int = 96) -> None:
    """Semi-UIR's NonLocalSparseAttention materialises a (N, h, K, I, J) tensor
    which OOMs a 16GB V100 on 1800x1350 UIEB images. The K (chunk-group) axis is
    independent, so looping over K slices gives identical math at a fraction of
    the peak memory."""
    from attention import NonLocalSparseAttention, batched_index_select

    def forward(self, input):
        N, _, H, W = input.shape
        x_embed = self.conv_match(input).view(N, -1, H * W).contiguous().permute(0, 2, 1)
        y_embed = self.conv_assembly(input).view(N, -1, H * W).contiguous().permute(0, 2, 1)
        L, C = x_embed.shape[-2:]
        hash_buckets = min(L // self.chunk_size + (L // self.chunk_size) % 2, 128)
        hash_codes = self.LSH(hash_buckets, x_embed).detach()
        _, indices = hash_codes.sort(dim=-1)
        _, undo_sort = indices.sort(dim=-1)
        mod_indices = indices % L
        x_embed_sorted = batched_index_select(x_embed, mod_indices)
        y_embed_sorted = batched_index_select(y_embed, mod_indices)
        padding = self.chunk_size - L % self.chunk_size if L % self.chunk_size != 0 else 0
        x_att_buckets = torch.reshape(x_embed_sorted, (N, self.n_hashes, -1, C))
        y_att_buckets = torch.reshape(y_embed_sorted, (N, self.n_hashes, -1, C * self.reduction))
        if padding:
            x_att_buckets = torch.cat(
                [x_att_buckets, x_att_buckets[:, :, -padding:, :].clone()], dim=2)
            y_att_buckets = torch.cat(
                [y_att_buckets, y_att_buckets[:, :, -padding:, :].clone()], dim=2)
        E2 = C * self.reduction
        x_att_buckets = torch.reshape(
            x_att_buckets, (N, self.n_hashes, -1, self.chunk_size, C))
        y_att_buckets = torch.reshape(
            y_att_buckets, (N, self.n_hashes, -1, self.chunk_size, E2))
        x_match = F.normalize(x_att_buckets, p=2, dim=-1, eps=5e-5)
        x_match = self.add_adjacent_buckets(x_match)
        y_att_buckets = self.add_adjacent_buckets(y_att_buckets)

        K, I = x_att_buckets.shape[2], x_att_buckets.shape[3]
        ret = torch.empty((N, self.n_hashes, K, I, E2),
                          dtype=x_att_buckets.dtype, device=x_att_buckets.device)
        bs = torch.empty((N, self.n_hashes, K, I),
                         dtype=x_att_buckets.dtype, device=x_att_buckets.device)
        for k0 in range(0, K, chunk_k):
            k1 = min(K, k0 + chunk_k)
            raw = torch.einsum("bhkie,bhkje->bhkij",
                               x_att_buckets[:, :, k0:k1], x_match[:, :, k0:k1])
            lb = torch.logsumexp(raw, dim=-1, keepdim=True)
            sc = torch.exp(raw - lb)
            ret[:, :, k0:k1] = torch.einsum("bukij,bukje->bukie", sc,
                                            y_att_buckets[:, :, k0:k1])
            bs[:, :, k0:k1] = lb.squeeze(-1)
            del raw, lb, sc

        bucket_score = torch.reshape(bs, (N, self.n_hashes, -1))
        ret = torch.reshape(ret, (N, self.n_hashes, -1, E2))
        if padding:
            ret = ret[:, :, :-padding, :].clone()
            bucket_score = bucket_score[:, :, :-padding].clone()
        ret = torch.reshape(ret, (N, -1, E2))
        bucket_score = torch.reshape(bucket_score, (N, -1))
        ret = batched_index_select(ret, undo_sort)
        bucket_score = bucket_score.gather(1, undo_sort)
        ret = torch.reshape(ret, (N, self.n_hashes, L, E2))
        bucket_score = torch.reshape(bucket_score, (N, self.n_hashes, L, 1))
        probs = F.softmax(bucket_score, dim=1)
        ret = torch.sum(ret * probs, dim=1)
        ret = ret.permute(0, 2, 1).view(N, -1, H, W).contiguous() * self.res_scale + input
        return ret

    NonLocalSparseAttention.forward = forward
    print("[semi-uir] mem-efficient attention patch enabled (chunk_k=%d)" % chunk_k, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--uir-dir", type=Path, default=UIR_DIR,
                    help="path to a clone of https://github.com/Huang-ShiRui/Semi-UIR.git")
    ap.add_argument("--ckpt", type=Path, default=None,
                    help="default: <uir-dir>/pretrained/model.pth")
    ap.add_argument("--names-npz", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--npz", type=Path, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-full-metrics", action="store_true")
    ap.add_argument("--skip-lpips", action="store_true")
    ap.add_argument("--save-pred-dir", type=Path, default=None)
    ap.add_argument("--mem-efficient-attn", action="store_true")
    ap.add_argument("--attn-chunk-k", type=int, default=96)
    args = ap.parse_args()
    if args.ckpt is None:
        args.ckpt = args.uir_dir / "pretrained" / "model.pth"
    if not args.ckpt.exists() and (HERE / "external" / "uie_baselines" / "Semi-UIR").exists():
        # repo layout: scripts/ next to external checkouts
        args.uir_dir = HERE / "external" / "uie_baselines" / "Semi-UIR"
        if args.ckpt == UIR_DIR / "pretrained" / "model.pth":
            args.ckpt = args.uir_dir / "pretrained" / "model.pth"

    install_mmcv_shim()
    install_utils_stub()
    sys.path.insert(0, str(args.uir_dir))
    import xbench  # noqa: E402
    from test_crop_compare_full import (  # noqa: E402
        calculate_psnr, calculate_ssim, edge_psnr, gradient_similarity, uiqm, uciqe,
    )
    from estimate_illumination import luminance_estimation  # noqa: E402
    from model import AIMnet  # noqa: E402

    if args.mem_efficient_attn:
        patch_attention_mem_efficient(args.attn_chunk_k)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
    sd = {k[len("module."):] if k.startswith("module.") else k: v for k, v in sd.items()}
    model = AIMnet()
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print("[semi-uir] ckpt epoch=%s keys=%d missing=%d unexpected=%d" % (
        ck.get("epoch") if isinstance(ck, dict) else None, len(sd),
        len(missing), len(unexpected)), flush=True)
    if missing or unexpected:
        print("[semi-uir] missing:", list(missing)[:5], "unexpected:", list(unexpected)[:5],
              flush=True)
        raise SystemExit("state_dict mismatch")
    n_param = sum(p.numel() for p in model.parameters())
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    print("[semi-uir] loaded %.3fM params on %s (%.1fs)" % (
        n_param / 1e6, device, time.time() - t0), flush=True)

    z = np.load(args.names_npz, allow_pickle=True)
    names = [str(n) for n in z["names"]]
    grp = z["groups"].astype(str)
    N = len(names) if not args.limit else min(args.limit, len(names))
    print("[semi-uir] evaluating %d pairs full_metrics=%s" % (
        N, not args.no_full_metrics), flush=True)

    lpips_fn = None
    if not args.no_full_metrics and not args.skip_lpips:
        import lpips
        lpips_fn = lpips.LPIPS(net="alex").to(device).eval()

    metrics = ["psnr", "ssim"]
    if not args.no_full_metrics:
        metrics = METRICS if lpips_fn is not None else [m for m in METRICS if m != "lpips"]
    rec = {m: np.zeros(N, dtype=np.float64) for m in metrics}
    if args.save_pred_dir:
        args.save_pred_dir.mkdir(parents=True, exist_ok=True)

    with torch.inference_mode():
        for i, fname in enumerate(names[:N]):
            inp = args.data / "test/input" / fname
            tgt = args.data / "test/target" / fname
            a_np, b_np = xbench.prepare(inp, tgt, "full", 256)
            h, w = a_np.shape[:2]
            a_pil = Image.open(inp).convert("RGB")
            la_np = luminance_estimation(a_pil)  # uint8 HxWx3, classical, no weights
            x_pad = xbench.pad_to(a_np, 16)
            la_pad = xbench.pad_to(la_np, 16)
            x = xbench.to_tensor(x_pad).unsqueeze(0).to(device)
            la = torch.from_numpy(la_pad.transpose(2, 0, 1).copy()).float().div_(255.0)
            la = la.unsqueeze(0).to(device)
            gt = xbench.to_tensor(b_np).unsqueeze(0).to(device).float()
            try:
                out, _ = model(x, la)
            except Exception:
                print("[semi-uir] forward failed on %s size=%dx%d padded=%dx%d" % (
                    fname, h, w, x.shape[-2], x.shape[-1]), flush=True)
                raise
            pred = out[:, :, :h, :w].float().clamp(0.0, 1.0)
            if args.save_pred_dir:
                arr = (pred[0].permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
                Image.fromarray(arr).save(args.save_pred_dir / (Path(fname).stem + ".png"))
            rec["psnr"][i] = calculate_psnr(pred, gt)
            rec["ssim"][i] = calculate_ssim(pred, gt)
            if not args.no_full_metrics:
                if lpips_fn is not None:
                    rec["lpips"][i] = float(lpips_fn(pred * 2 - 1, gt * 2 - 1).item())
                rec["edge_psnr"][i] = edge_psnr(pred, gt)
                rec["grad_sim"][i] = gradient_similarity(pred, gt)
                p_np = pred[0].permute(1, 2, 0).cpu().numpy()
                rec["uiqm"][i] = uiqm(p_np)
                rec["uciqe"][i] = uciqe(p_np)
            if (i + 1) % 25 == 0 or i + 1 == N:
                el = time.time() - t0
                print("  [%d/%d] %.0fs eta %.0fs" % (
                    i + 1, N, el, el / (i + 1) * (N - i - 1)), flush=True)
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    g = grp[:N]
    res = {"tag": "semiuir_official", "n": N, "params": int(n_param),
           "seconds": round(time.time() - t0, 1), "metrics": {}}
    wsum = sum(GROUPS_W[gg] for gg in GROUPS if (g == gg).any())
    for m in metrics:
        arr = rec[m]
        groups = {gg: float(arr[g == gg].mean()) for gg in GROUPS if (g == gg).any()}
        weighted = float(sum(GROUPS_W[gg] * groups[gg] for gg in groups) / wsum)
        res["metrics"][m] = {"pooled": float(arr.mean()), "groups": groups,
                             "official_weighted": weighted}
        print("[semi-uir] %-9s pooled=%.5f weighted=%.5f groups=%s" % (
            m, arr.mean(), weighted, {k: round(v, 5) for k, v in groups.items()}),
            flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    if args.npz:
        arrays = {"names": np.array(names[:N]), "groups": g}
        for m in metrics:
            arrays[m] = rec[m]
        np.savez_compressed(args.npz, **arrays)
        print("[semi-uir] saved %s" % args.npz, flush=True)
    print("[semi-uir] saved %s (%.0fs)" % (args.out, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
