from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F

from train_rgb_v7 import RGBTargetDataset, RGBEnhancerV7


# ===========================================================================
# 基础指标
# ===========================================================================
def _gaussian_kernel_1d(window_size, sigma, device):
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    return g / g.sum()


def calculate_psnr(output, target):
    output = output.clamp(0.0, 1.0)
    target = target.clamp(0.0, 1.0)
    mse = F.mse_loss(output, target).item()
    if mse <= 1e-12:
        return 99.0
    return float(10.0 * np.log10(1.0 / mse))


def calculate_ssim(output, target, window_size=11, sigma=1.5):
    output = output.clamp(0.0, 1.0).float()
    target = target.clamp(0.0, 1.0).float()
    if output.shape[-1] < window_size or output.shape[-2] < window_size:
        return 0.0
    device = output.device
    channels = output.size(1)
    g1d = _gaussian_kernel_1d(window_size, sigma, device)
    kernel_2d = g1d.unsqueeze(0) * g1d.unsqueeze(1)
    kernel = kernel_2d.unsqueeze(0).unsqueeze(1).expand(
        channels, 1, window_size, window_size,
    )
    pad = window_size // 2
    mu1 = F.conv2d(output, kernel, padding=pad, groups=channels)
    mu2 = F.conv2d(target, kernel, padding=pad, groups=channels)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = F.conv2d(output * output, kernel, padding=pad, groups=channels) - mu1_sq
    sigma2_sq = F.conv2d(target * target, kernel, padding=pad, groups=channels) - mu2_sq
    sigma12 = F.conv2d(output * target, kernel, padding=pad, groups=channels) - mu1_mu2
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / (
        (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    )
    return float(ssim_map.mean().item())


# ===========================================================================
# 边缘 / 梯度
# ===========================================================================
def _sobel_kernels(device, dtype=torch.float32):
    kx = torch.tensor(
        [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=dtype, device=device,
    ).view(1, 1, 3, 3)
    ky = kx.transpose(-1, -2)
    return kx, ky


def sobel_mag(x: torch.Tensor) -> torch.Tensor:
    """x: [B, 3, H, W] -> [B, 1, H, W]"""
    gray = x.mean(dim=1, keepdim=True)
    kx, ky = _sobel_kernels(x.device, x.dtype)
    gx = F.conv2d(gray, kx, padding=1)
    gy = F.conv2d(gray, ky, padding=1)
    return torch.sqrt(gx ** 2 + gy ** 2 + 1e-6)


def edge_energy(x: torch.Tensor) -> float:
    return float(sobel_mag(x).mean().item())


def edge_psnr(output: torch.Tensor, target: torch.Tensor) -> float:
    mask = (sobel_mag(target) > sobel_mag(target).flatten(2).quantile(0.9, dim=-1).view(-1, 1, 1, 1)).float()
    diff = (output - target) ** 2 * mask
    mse = (diff.sum() / (mask.sum() * output.size(1) + 1e-6)).item()
    if mse <= 1e-12:
        return 99.0
    return float(10.0 * np.log10(1.0 / mse))


def gradient_similarity(output: torch.Tensor, target: torch.Tensor) -> float:
    go = output.mean(dim=1, keepdim=True)
    gt = target.mean(dim=1, keepdim=True)
    kx, ky = _sobel_kernels(output.device, output.dtype)
    ox = F.conv2d(go, kx, padding=1)
    oy = F.conv2d(go, ky, padding=1)
    tx = F.conv2d(gt, kx, padding=1)
    ty = F.conv2d(gt, ky, padding=1)
    dot = ox * tx + oy * ty
    no = torch.sqrt(ox ** 2 + oy ** 2 + 1e-6)
    nt = torch.sqrt(tx ** 2 + ty ** 2 + 1e-6)
    cos = dot / (no * nt)
    mask = (sobel_mag(target) > sobel_mag(target).flatten(2).quantile(0.9, dim=-1).view(-1, 1, 1, 1)).float()
    return float((cos * mask).sum().item() / (mask.sum().item() + 1e-6))


# ===========================================================================
# UIQM / UCIQE
# ===========================================================================
def _uicm(img):
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    rg = r - g
    yb = (r + g) / 2 - b
    return float(np.sqrt(rg.std() ** 2 + yb.std() ** 2)
                 + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))


def _uism(img):
    from scipy.signal import convolve2d
    gray = img.mean(axis=2)
    kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)
    edges = convolve2d(gray, kernel, mode="same")
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
    sobel_y = sobel_x.T
    gx = convolve2d(gray, sobel_x, mode="same")
    gy = convolve2d(gray, sobel_y, mode="same")
    sobel = np.sqrt(gx ** 2 + gy ** 2)
    return float((edges * sobel).mean())


def _uiconm(img):
    gray = img.mean(axis=2)
    h, w = gray.shape
    bs = 32
    cs = []
    for i in range(0, h - bs, bs):
        for j in range(0, w - bs, bs):
            block = gray[i:i + bs, j:j + bs]
            if block.std() > 1e-6:
                cs.append(block.std())
    return float(np.mean(cs)) if cs else 0.0


def uiqm(img):
    return 0.0282 * _uicm(img) + 0.2953 * _uism(img) + 3.5753 * _uiconm(img)


def uciqe(img):
    import cv2
    img_uint8 = (img * 255).astype(np.uint8)
    lab = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2LAB).astype(np.float32)
    a = lab[..., 1] - 128
    b = lab[..., 2] - 128
    chroma = np.sqrt(a ** 2 + b ** 2)
    sigma_c = chroma.std() / 255.0
    l = lab[..., 0] * 100.0 / 255.0
    con_l = (np.percentile(l, 99) - np.percentile(l, 1)) / 100.0
    hsv = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2HSV)
    mu_s = (hsv[..., 1].astype(np.float32) / 255.0).mean()
    return float(0.4680 * sigma_c + 0.2745 * con_l + 0.2576 * mu_s)


# ===========================================================================
# 下游任务代理：YOLO 检测统计（可选）
# ===========================================================================
class YoloProxy:
    """
    用预训练 YOLOv8n 统计检测到的目标数量和平均置信度。
    注意：这不是真正的 mAP（UVMulti 没有检测标注），
    而是"图像可检测性"的代理指标。
    """

    def __init__(self, device, conf_thresh=0.25):
        try:
            from ultralytics import YOLO
        except ImportError:
            raise RuntimeError("ultralytics not installed: pip install ultralytics")

        self.model = YOLO("yolov8n.pt")
        self.device = str(device)
        self.conf_thresh = conf_thresh
        self.model.to(self.device)

    def __call__(self, img_tensor: torch.Tensor) -> tuple[int, float]:
        """
        img_tensor: [3, H, W] in [0, 1]
        返回 (num_detections, mean_confidence)
        """
        arr = (img_tensor.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)

        results = self.model(arr, verbose=False, conf=self.conf_thresh)

        if len(results) == 0 or results[0].boxes is None:
            return 0, 0.0

        boxes = results[0].boxes
        n = len(boxes)
        if n == 0:
            return 0, 0.0

        confs = boxes.conf.cpu().numpy()
        return int(n), float(confs.mean())


# ===========================================================================
# 单模型评估
# ===========================================================================
METRIC_KEYS = (
    "l1", "psnr", "ssim", "lpips",
    "edge_psnr", "grad_sim",
    "output_edge", "target_edge",
    "uiqm", "uciqe",
    "yolo_count", "yolo_conf",
)


def evaluate_model(name, checkpoint_path, dataset, device, lpips_fn=None, yolo=None):
    print()
    print("=" * 80)
    print(f"Evaluating: {name}")
    print(f"Checkpoint: {checkpoint_path}")
    print("=" * 80)

    if not checkpoint_path.exists():
        print("  [skip] checkpoint not found")
        return {}

    model = RGBEnhancerV7(
        wide=True, deep=True, use_fdfef=True, use_ssm=True,
    ).to(device)

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = ckpt["model"] if "model" in ckpt else ckpt
    model.load_state_dict(state)
    model.eval()

    totals = {k: 0.0 for k in METRIC_KEYS}
    count = len(dataset)
    t0 = time.time()

    with torch.inference_mode():
        for item in range(count):
            rgb, target = dataset[item]
            rgb_b = rgb.unsqueeze(0).to(device)
            tgt_b = target.unsqueeze(0).to(device)

            output = model(rgb_b).clamp(0.0, 1.0)

            totals["l1"] += F.l1_loss(output, tgt_b).item()
            totals["psnr"] += calculate_psnr(output, tgt_b)
            totals["ssim"] += calculate_ssim(output, tgt_b)
            totals["edge_psnr"] += edge_psnr(output, tgt_b)
            totals["grad_sim"] += gradient_similarity(output, tgt_b)
            totals["output_edge"] += edge_energy(output)
            totals["target_edge"] += edge_energy(tgt_b)

            if lpips_fn is not None:
                totals["lpips"] += lpips_fn(output * 2 - 1, tgt_b * 2 - 1).item()

            out_np = output[0].detach().cpu().permute(1, 2, 0).numpy()
            try:
                totals["uiqm"] += uiqm(out_np)
                totals["uciqe"] += uciqe(out_np)
            except Exception:
                pass

            if yolo is not None:
                n, conf = yolo(output[0])
                totals["yolo_count"] += n
                totals["yolo_conf"] += conf

            if (item + 1) % 30 == 0:
                elapsed = time.time() - t0
                eta = elapsed / (item + 1) * (count - item - 1)
                print(f"  [{item + 1}/{count}] elapsed={elapsed:.0f}s eta={eta:.0f}s")

    avg = {k: totals[k] / count for k in METRIC_KEYS}
    avg["_time"] = time.time() - t0

    print()
    print(f"  ── Pixel ──")
    print(f"    L1      : {avg['l1']:.6f}")
    print(f"    PSNR    : {avg['psnr']:.3f} dB")
    print(f"    SSIM    : {avg['ssim']:.4f}")
    if lpips_fn is not None:
        print(f"    LPIPS   : {avg['lpips']:.4f}")

    print(f"  ── Edge ──")
    print(f"    E-PSNR  : {avg['edge_psnr']:.3f} dB")
    print(f"    GradSim : {avg['grad_sim']:.4f}")
    print(f"    OutEdge : {avg['output_edge']:.4f}")
    print(f"    Out/Tgt : {avg['output_edge'] / avg['target_edge']:.4f}")

    print(f"  ── Perceptual ──")
    print(f"    UIQM    : {avg['uiqm']:.4f}")
    print(f"    UCIQE   : {avg['uciqe']:.4f}")

    if yolo is not None:
        print(f"  ── Downstream proxy (YOLOv8n) ──")
        print(f"    Det count : {avg['yolo_count']:.2f}")
        print(f"    Mean conf : {avg['yolo_conf']:.4f}")

    print(f"  Time: {avg['_time']:.0f}s")

    return avg


# ===========================================================================
# Target 参考上限
# ===========================================================================
def evaluate_target_reference(dataset, device, lpips_fn=None, yolo=None):
    """
    计算 target 相对自身的指标（作为上限参考）。
    因为 target 是"标准答案"，PSNR 应为 99，所以这里改为：
    - target vs smoothed(target)：衡量 target 自身的高频能量
    - target 的 UIQM/UCIQE/YOLO 统计
    """
    print()
    print("=" * 80)
    print("Reference: Target (upper bound reference)")
    print("=" * 80)

    totals = {k: 0.0 for k in METRIC_KEYS}
    count = len(dataset)

    with torch.inference_mode():
        for item in range(count):
            _, target = dataset[item]
            tgt_b = target.unsqueeze(0).to(device)

            # target vs 5x5 平滑后的 target
            kernel = torch.ones(1, 1, 5, 5, device=device) / 25.0
            kernel = kernel.expand(3, 1, 5, 5)
            smoothed = F.conv2d(tgt_b, kernel, padding=2, groups=3)

            totals["psnr"] += calculate_psnr(smoothed, tgt_b)
            totals["ssim"] += calculate_ssim(smoothed, tgt_b)
            totals["target_edge"] += edge_energy(tgt_b)

            tgt_np = tgt_b[0].detach().cpu().permute(1, 2, 0).numpy()
            try:
                totals["uiqm"] += uiqm(tgt_np)
                totals["uciqe"] += uciqe(tgt_np)
            except Exception:
                pass

            if yolo is not None:
                n, conf = yolo(tgt_b[0])
                totals["yolo_count"] += n
                totals["yolo_conf"] += conf

            if (item + 1) % 30 == 0:
                print(f"  Processed {item + 1}/{count}")

    avg = {k: totals[k] / count for k in METRIC_KEYS}

    print()
    print(f"  Target vs Smoothed : PSNR {avg['psnr']:.3f} dB, SSIM {avg['ssim']:.4f}")
    print(f"  Target Edge energy : {avg['target_edge']:.4f}")
    print(f"  Target UIQM        : {avg['uiqm']:.4f}")
    print(f"  Target UCIQE       : {avg['uciqe']:.4f}")
    if yolo is not None:
        print(f"  Target YOLO        : count={avg['yolo_count']:.2f}, conf={avg['yolo_conf']:.4f}")

    return avg


# ===========================================================================
# Main
# ===========================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--start", type=int, default=602)
    parser.add_argument("--end", type=int, default=733)
    parser.add_argument(
        "--device", type=str, default="cpu",
        choices=["cpu", "cuda", "auto"],
    )
    parser.add_argument("--skip-lpips", action="store_true")
    parser.add_argument("--skip-yolo", action="store_true",
                        help="跳过 YOLO 下游代理（需要 ultralytics）")
    parser.add_argument("--limit", type=int, default=0,
                        help="只评估前 N 张，0 表示全部")
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    print("=" * 80)
    print(f"Device : {device}")
    print("=" * 80)

    dataset = RGBTargetDataset(
        root=args.root, start=args.start, end=args.end,
        crop_size=128, training=False,
    )

    if args.limit > 0:
        dataset.indices = dataset.indices[:args.limit]
        print(f"Limited to first {args.limit} frames")

    print(f"Validation samples: {len(dataset)}")

    # LPIPS
    lpips_fn = None
    if not args.skip_lpips:
        try:
            import lpips
            lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
            print("[info] LPIPS enabled")
        except ImportError:
            print("[warn] lpips not installed, skipping")

    # YOLO proxy
    yolo = None
    if not args.skip_yolo:
        try:
            yolo = YoloProxy(device)
            print("[info] YOLOv8n downstream proxy enabled")
        except Exception as e:
            print(f"[warn] YOLO proxy disabled: {e}")
            print("       pip install ultralytics")

    results = {}

    # Target 参考
    r = evaluate_target_reference(dataset, device, lpips_fn, yolo)
    results["Target (reference)"] = r

    # 三个 crop 模型
    configs = [
        ("crop 128 (v7)", args.root / "checkpoints_rgb_v7_ssm" / "best.pt"),
        ("crop 192", args.root / "checkpoints_rgb_v7_crop192" / "best.pt"),
        ("crop 256", args.root / "checkpoints_rgb_v7_crop256" / "best.pt"),
    ]

    for name, path in configs:
        r = evaluate_model(name, path, dataset, device, lpips_fn, yolo)
        if r:
            results[name] = r

    # ---------------------------------------------------------------------
    # FINAL SUMMARY
    # ---------------------------------------------------------------------
    print()
    print("=" * 110)
    print("FINAL SUMMARY")
    print("=" * 110)

    header = (
        f"{'Model':<22s} {'PSNR':>8s} {'SSIM':>8s} {'LPIPS':>8s} "
        f"{'E-PSNR':>8s} {'GradSim':>8s} {'UIQM':>8s} {'UCIQE':>8s}"
    )
    if yolo is not None:
        header += f" {'Det':>6s} {'Conf':>7s}"
    print(header)
    print("-" * 110)

    for name, r in results.items():
        lpips_str = f"{r['lpips']:>8.4f}" if lpips_fn is not None else f"{'--':>8s}"
        line = (
            f"{name:<22s} "
            f"{r['psnr']:>8.3f} {r['ssim']:>8.4f} {lpips_str} "
            f"{r['edge_psnr']:>8.3f} {r['grad_sim']:>8.4f} "
            f"{r['uiqm']:>8.4f} {r['uciqe']:>8.4f}"
        )
        if yolo is not None:
            line += f" {r['yolo_count']:>6.2f} {r['yolo_conf']:>7.4f}"
        print(line)

    # ---------------------------------------------------------------------
    # 与 v7 (crop128) 的对比
    # ---------------------------------------------------------------------
    if "crop 128 (v7)" in results:
        base = results["crop 128 (v7)"]
        print()
        print("=" * 110)
        print("IMPROVEMENT over crop 128 (v7 baseline)")
        print("=" * 110)

        for name, r in results.items():
            if name in ("crop 128 (v7)", "Target (reference)"):
                continue

            print(f"\n{name}:")
            def mark(v, thresh):
                if v > thresh: return "[+]"
                elif v < -thresh: return "[-]"
                return "[=]"

            print(f"  PSNR       {r['psnr'] - base['psnr']:+.4f} dB    {mark(r['psnr'] - base['psnr'], 0.1)}")
            print(f"  SSIM       {r['ssim'] - base['ssim']:+.4f}       {mark(r['ssim'] - base['ssim'], 0.001)}")
            print(f"  Edge PSNR  {r['edge_psnr'] - base['edge_psnr']:+.4f} dB    {mark(r['edge_psnr'] - base['edge_psnr'], 0.2)}")
            print(f"  Grad Sim   {r['grad_sim'] - base['grad_sim']:+.4f}       {mark(r['grad_sim'] - base['grad_sim'], 0.002)}")
            print(f"  UIQM       {r['uiqm'] - base['uiqm']:+.4f}       {mark(r['uiqm'] - base['uiqm'], 0.005)}")
            print(f"  UCIQE      {r['uciqe'] - base['uciqe']:+.4f}       {mark(r['uciqe'] - base['uciqe'], 0.005)}")
            if lpips_fn is not None:
                d = r['lpips'] - base['lpips']
                print(f"  LPIPS      {d:+.4f}       {'[+]' if d < -0.001 else ('[-]' if d > 0.001 else '[=]')}")
            if yolo is not None:
                print(f"  Det count  {r['yolo_count'] - base['yolo_count']:+.2f}")
                print(f"  Mean conf  {r['yolo_conf'] - base['yolo_conf']:+.4f}")

    print()
    print("=" * 110)
    print("Notes:")
    print("  - 'Target (reference)' 是 target vs 平滑target，衡量 target 自身高频能量")
    print("  - YOLO Det/Conf 是下游任务代理：不是 mAP（UVMulti 无检测标注）")
    print("    Det 越多、Conf 越高，说明图像对检测器更友好")
    print("=" * 110)


if __name__ == "__main__":
    main()