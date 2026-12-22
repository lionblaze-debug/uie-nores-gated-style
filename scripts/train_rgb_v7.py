from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

try:
    import torchvision
    from torchvision import models as tv_models
    HAS_TORCHVISION = True
except ImportError:
    HAS_TORCHVISION = False
    print("[warn] torchvision not available; perceptual loss disabled.")


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(preferred: str = "auto") -> torch.device:
    if preferred == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(preferred)


def find_by_stem(folder: Path, stem: str, extensions: tuple[str, ...]) -> Path:
    for ext in extensions:
        path = folder / f"{stem}{ext}"
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Cannot find {stem} in {folder}; tried extensions: {extensions}"
    )


def load_rgb(path: Path) -> torch.Tensor:
    image = Image.open(path).convert("RGB")
    array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class RGBTargetDataset(Dataset):
    def __init__(
        self,
        root: Path,
        start: int,
        end: int,
        crop_size: int,
        training: bool,
    ) -> None:
        split_dir = root / ("train" if training else "val")
        self.rgb_dir = split_dir / "rgb"
        self.target_dir = split_dir / "target"
        self.indices = list(range(start, end + 1))
        self.crop_size = crop_size
        self.training = training

        for index in self.indices:
            stem = f"{index:05d}"
            find_by_stem(self.rgb_dir, stem, (".jpg", ".jpeg", ".png"))
            find_by_stem(self.target_dir, stem, (".jpg", ".jpeg", ".png"))

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int):
        stem = f"{self.indices[item]:05d}"

        rgb = load_rgb(find_by_stem(self.rgb_dir, stem, (".jpg", ".jpeg", ".png")))
        target = load_rgb(find_by_stem(self.target_dir, stem, (".jpg", ".jpeg", ".png")))

        if rgb.shape[-2:] != target.shape[-2:]:
            target = F.interpolate(
                target.unsqueeze(0),
                size=rgb.shape[-2:],
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)

        if self.training:
            height, width = rgb.shape[-2:]
            crop = min(self.crop_size, height, width)

            top = random.randint(0, height - crop)
            left = random.randint(0, width - crop)

            rgb = rgb[:, top:top + crop, left:left + crop]
            target = target[:, top:top + crop, left:left + crop]

            if random.random() < 0.5:
                rgb = rgb.flip(-1)
                target = target.flip(-1)

        return rgb, target


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------
def gradient_loss(output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    out_dx = output[:, :, :, 1:] - output[:, :, :, :-1]
    out_dy = output[:, :, 1:, :] - output[:, :, :-1, :]
    tgt_dx = target[:, :, :, 1:] - target[:, :, :, :-1]
    tgt_dy = target[:, :, 1:, :] - target[:, :, :-1, :]
    return F.l1_loss(out_dx, tgt_dx) + F.l1_loss(out_dy, tgt_dy)


class PerceptualLoss(nn.Module):
    def __init__(self, device: torch.device) -> None:
        super().__init__()
        if not HAS_TORCHVISION:
            raise RuntimeError("torchvision not installed")

        vgg = tv_models.vgg16(weights=tv_models.VGG16_Weights.IMAGENET1K_V1)
        self.features = nn.Sequential(
            vgg.features[:4],
            vgg.features[4:9],
            vgg.features[9:16],
        ).to(device).eval()

        for p in self.features.parameters():
            p.requires_grad = False

        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        )

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std

    def forward(self, output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        out = self._normalize(output.float())
        tgt = self._normalize(target.float())

        loss = 0.0
        for layer in self.features:
            out = layer(out)
            tgt = layer(tgt)
            loss = loss + F.l1_loss(out, tgt)
        return loss


# ---------------------------------------------------------------------------
# Basic blocks
# ---------------------------------------------------------------------------
class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, 3, stride=stride, padding=1,
        )
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.act = nn.LeakyReLU(0.1, inplace=True)

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, 1, stride=stride)
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.conv1(x))
        out = self.conv2(out)
        out = out + self.shortcut(x)
        return self.act(out)


class FDFEF(nn.Module):
    """频域特征增强融合模块。

    bands=False: original single 1x1 amplitude/phase gate shared over all bins.
    bands=True : three radial-band (low/mid/high, normalised to Nyquist in
    cycles per pixel so the bands keep the same pixel-scale meaning from
    256 crops to 1280x720) copies of the gate.  With masks that sum to 1 and
    the three copies initialised from the original conv weights, the output is
    exactly the original FDFEF at step 0.
    """

    def __init__(self, channels: int, bands: bool = False,
                 band_edges: tuple[float, float] = (0.25, 0.55),
                 band_width: float = 0.06) -> None:
        super().__init__()
        self.bands = bool(bands)
        self.band_edges = (float(band_edges[0]), float(band_edges[1]))
        self.band_width = float(band_width)

        def _amp():
            return nn.Sequential(
                nn.Conv2d(channels, channels // 2, 1),
                nn.LeakyReLU(0.1, inplace=True),
                nn.Conv2d(channels // 2, channels, 1),
                nn.Sigmoid(),
            )

        def _phase():
            return nn.Sequential(
                nn.Conv2d(channels, channels // 2, 1),
                nn.LeakyReLU(0.1, inplace=True),
                nn.Conv2d(channels // 2, channels, 1),
            )

        if self.bands:
            self.band_amp = nn.ModuleList([_amp() for _ in range(3)])
            self.band_phase = nn.ModuleList([_phase() for _ in range(3)])
        else:
            self.amp_conv = _amp()
            self.phase_conv = _phase()

        self.spatial_fuse = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(channels, channels, 1),
        )

    def _band_masks(self, h: int, w: int, device, dtype):
        """Soft radial masks (low, mid, high) on the rfft2 half-spectrum.

        r is frequency / Nyquist = cycles-per-feature-pixel / 0.5, so the band
        edges are pixel-scale quantities independent of the input size.
        """
        fy = torch.fft.fftfreq(h, device=device, dtype=torch.float32)
        fx = torch.fft.rfftfreq(w, device=device, dtype=torch.float32)
        r = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2) / 0.5
        e1, e2 = self.band_edges
        tw = max(self.band_width, 1e-3)
        s1 = torch.sigmoid((r - e1) / tw)
        s2 = torch.sigmoid((r - e2) / tw)
        w_low = 1.0 - s1
        w_mid = s1 - s2
        w_high = s2
        return (w_low.to(dtype)[None, None], w_mid.to(dtype)[None, None],
                w_high.to(dtype)[None, None])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_dtype = x.dtype

        with torch.cuda.amp.autocast(enabled=False):
            x_fp32 = x.float()
            fft = torch.fft.rfft2(x_fp32, norm="ortho")
            magnitude = fft.abs()
            phase = fft.angle()

            if self.bands:
                ws = self._band_masks(x.shape[-2], x.shape[-1], x.device,
                                      magnitude.dtype)
                amp_gate = torch.zeros_like(magnitude)
                phase_delta = torch.zeros_like(magnitude)
                for b in range(3):
                    wb = ws[b]
                    amp_gate = amp_gate + wb * self.band_amp[b](magnitude)
                    phase_delta = phase_delta + wb * self.band_phase[b](magnitude)
                magnitude_enhanced = magnitude * (1.0 + amp_gate)
                phase_enhanced = phase + 0.1 * torch.tanh(phase_delta)
            else:
                amp_gate = self.amp_conv(magnitude)
                magnitude_enhanced = magnitude * (1.0 + amp_gate)

                phase_delta = self.phase_conv(magnitude)
                phase_enhanced = phase + 0.1 * torch.tanh(phase_delta)

            fft_enhanced = magnitude_enhanced * torch.exp(1j * phase_enhanced)
            x_freq = torch.fft.irfft2(
                fft_enhanced, s=x.shape[-2:], norm="ortho",
            )

        x_freq = x_freq.to(out_dtype)
        fused = self.spatial_fuse(torch.cat([x, x_freq], dim=1))
        return x + fused


# ---------------------------------------------------------------------------
# Pure PyTorch SSM
# ---------------------------------------------------------------------------
class SimpleSSM(nn.Module):
    """
    纯 PyTorch 实现的简化状态空间模型。

    核心公式：
        h_t = A_bar * h_{t-1} + B_bar_t * x_t
        y_t = C_t · h_t + D * x_t

    特性：
        - A 是可学习对角矩阵（与输入无关）
        - B、C、D 依赖输入（选择性）
        - 单向扫描，双向可用两个方向拼接
        - 不需要 mamba_ssm 等外部库
    """

    def __init__(
        self,
        channels: int,
        d_state: int = 16,
        expand: int = 2,
        bidirectional: bool = True,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.d_state = d_state
        self.expand = expand
        self.bidirectional = bidirectional

        d_inner = channels * expand

        # 输入投影：[C] -> [2 * d_inner]，用于 x 和 gate
        self.in_proj = nn.Linear(channels, d_inner * 2)

        # A 参数化（log 空间，保证稳定性）
        A_init = torch.arange(1, d_state + 1, dtype=torch.float32)
        self.A_log = nn.Parameter(
            torch.log(A_init).unsqueeze(0).repeat(d_inner, 1)
        )

        # 输入依赖的 B, C 投影
        self.B_proj = nn.Linear(d_inner, d_state)
        self.C_proj = nn.Linear(d_inner, d_state)

        # D：跳跃连接
        self.D = nn.Parameter(torch.ones(d_inner))

        # 输出投影
        self.out_proj = nn.Linear(d_inner, channels)

        # 如果双向，反向也要一套参数
        if bidirectional:
            self.in_proj_r = nn.Linear(channels, d_inner * 2)
            self.A_log_r = nn.Parameter(
                torch.log(A_init).unsqueeze(0).repeat(d_inner, 1)
            )
            self.B_proj_r = nn.Linear(d_inner, d_state)
            self.C_proj_r = nn.Linear(d_inner, d_state)
            self.D_r = nn.Parameter(torch.ones(d_inner))
            self.out_proj_r = nn.Linear(d_inner, channels)

    def _scan(
        self,
        x_seq: torch.Tensor,      # [B, L, d_inner]
        in_proj: nn.Linear,
        A_log: torch.Tensor,
        B_proj: nn.Linear,
        C_proj: nn.Linear,
        D: torch.Tensor,
        out_proj: nn.Linear,
        reverse: bool = False,
    ) -> torch.Tensor:
        if reverse:
            x_seq = x_seq.flip(dims=[1])

        B, L, C = x_seq.shape

        xz = in_proj(x_seq)
        x_in, z = xz.chunk(2, dim=-1)   # [B, L, d_inner] each

        B_t = B_proj(x_in)   # [B, L, d_state]
        C_t = C_proj(x_in)   # [B, L, d_state]

        A_bar = torch.exp(-torch.exp(A_log))   # [d_inner, d_state]

        # 逐步扫描
        h = torch.zeros(B, x_in.size(-1), self.d_state, device=x_seq.device)
        outputs = []

        for t in range(L):
            # h: [B, d_inner, d_state]
            h = h * A_bar.unsqueeze(0) + x_in[:, t].unsqueeze(-1) * B_t[:, t].unsqueeze(1)
            y_t = (h * C_t[:, t].unsqueeze(1)).sum(dim=-1) + D * x_in[:, t]
            outputs.append(y_t)

        y = torch.stack(outputs, dim=1)   # [B, L, d_inner]
        y = y * F.silu(z)
        y = out_proj(y)                   # [B, L, C]

        if reverse:
            y = y.flip(dims=[1])

        return y

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, C, H, W]"""
        B, C, H, W = x.shape
        L = H * W

        # [B, C, H, W] -> [B, L, C]
        x_seq = x.flatten(2).transpose(1, 2)

        # 前向扫描
        y_fwd = self._scan(
            x_seq,
            self.in_proj, self.A_log, self.B_proj, self.C_proj,
            self.D, self.out_proj, reverse=False,
        )

        if not self.bidirectional:
            y = y_fwd
        else:
            # 反向扫描
            y_bwd = self._scan(
                x_seq,
                self.in_proj_r, self.A_log_r, self.B_proj_r, self.C_proj_r,
                self.D_r, self.out_proj_r, reverse=True,
            )
            # 融合两个方向
            y = 0.5 * (y_fwd + y_bwd)

        # [B, L, C] -> [B, C, H, W]
        y = y.transpose(1, 2).reshape(B, C, H, W)

        # 残差
        return x + y


# ---------------------------------------------------------------------------
# Encoder block
# ---------------------------------------------------------------------------
class EncoderBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        deep: bool = False,
        use_fdfef: bool = False,
        fdfef_bands: bool = False,
        fdfef_band_edges: tuple[float, float] = (0.25, 0.55),
        fdfef_band_width: float = 0.06,
    ) -> None:
        super().__init__()
        self.res = ResidualBlock(in_channels, out_channels, stride=stride)
        self.deep = deep
        if deep:
            self.res2 = ResidualBlock(out_channels, out_channels, stride=1)

        self.use_fdfef = use_fdfef
        if use_fdfef:
            self.fdfef = FDFEF(out_channels, bands=fdfef_bands,
                               band_edges=fdfef_band_edges,
                               band_width=fdfef_band_width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.res(x)
        if self.deep:
            x = self.res2(x)
        if self.use_fdfef:
            x = self.fdfef(x)
        return x


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class RGBEnhancerV7(nn.Module):
    """
    Residual 编码器-解码器 + FDFEF + SSM。

    wide=True       -> 通道 24/48/96 -> 32/64/128
    deep=True       -> 每级多一个 ResidualBlock
    use_fdfef=True  -> 每级加 FDFEF
    use_ssm=True    -> 编码器最深一层后加 SSM
    """

    def __init__(
        self,
        wide: bool = False,
        deep: bool = False,
        use_fdfef: bool = False,
        use_ssm: bool = False,
        ssm_d_state: int = 16,
        ssm_expand: int = 2,
        ssm_bidirectional: bool = True,
        fdfef_bands: bool = False,
        fdfef_band_edges: tuple[float, float] = (0.25, 0.55),
        fdfef_band_width: float = 0.06,
    ) -> None:
        super().__init__()
        self.wide = wide
        self.deep = deep
        self.use_fdfef = use_fdfef
        self.use_ssm = use_ssm
        self.fdfef_bands = bool(fdfef_bands)

        c1 = 32 if wide else 24
        c2 = 64 if wide else 48
        c3 = 128 if wide else 96

        fb_kw = dict(fdfef_bands=fdfef_bands, fdfef_band_edges=fdfef_band_edges,
                     fdfef_band_width=fdfef_band_width)
        # Encoder
        self.enc1 = EncoderBlock(3, c1, stride=2, deep=deep, use_fdfef=use_fdfef,
                                 **fb_kw)
        self.enc2 = EncoderBlock(c1, c2, stride=2, deep=deep, use_fdfef=use_fdfef,
                                 **fb_kw)
        self.enc3 = EncoderBlock(c2, c3, stride=2, deep=deep, use_fdfef=use_fdfef,
                                 **fb_kw)

        # SSM 加在编码器最深一层之后
        if use_ssm:
            self.ssm = SimpleSSM(
                c3,
                d_state=ssm_d_state,
                expand=ssm_expand,
                bidirectional=ssm_bidirectional,
            )

        # Decoder
        self.dec2 = EncoderBlock(c3 + c2, c2, stride=1, deep=deep, use_fdfef=use_fdfef,
                                 **fb_kw)
        self.dec1 = EncoderBlock(c2 + c1, c1, stride=1, deep=deep, use_fdfef=use_fdfef,
                                 **fb_kw)

        self.out = nn.Conv2d(c1, 3, kernel_size=3, padding=1)

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        x1 = self.enc1(rgb)
        x2 = self.enc2(x1)
        x3 = self.enc3(x2)

        if self.use_ssm:
            x3 = self.ssm(x3)

        x = F.interpolate(x3, size=x2.shape[-2:], mode="bilinear", align_corners=False)
        x = self.dec2(torch.cat([x, x2], dim=1))

        x = F.interpolate(x, size=x1.shape[-2:], mode="bilinear", align_corners=False)
        x = self.dec1(torch.cat([x, x1], dim=1))

        x = F.interpolate(x, size=rgb.shape[-2:], mode="bilinear", align_corners=False)

        delta = 0.2 * torch.tanh(self.out(x))
        return (rgb + delta).clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# Train / Val
# ---------------------------------------------------------------------------
def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    perceptual: PerceptualLoss | None = None,
    perceptual_weight: float = 0.05,
    use_amp: bool = False,
) -> float:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    count = 0

    use_amp_cuda = use_amp and training and device.type == "cuda"

    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp_cuda)
        except TypeError:
            scaler = torch.cuda.amp.GradScaler(enabled=use_amp_cuda)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp_cuda)

    for rgb, target in loader:
        rgb = rgb.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        with torch.set_grad_enabled(training):
            if use_amp_cuda:
                with torch.cuda.amp.autocast(enabled=True):
                    output = model(rgb)
                    loss = F.l1_loss(output, target) + 0.1 * gradient_loss(output, target)
                    if perceptual is not None:
                        loss = loss + perceptual_weight * perceptual(output, target)
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                output = model(rgb)
                loss = F.l1_loss(output, target) + 0.1 * gradient_loss(output, target)
                if perceptual is not None:
                    loss = loss + perceptual_weight * perceptual(output, target)
                if training:
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()

        total_loss += loss.item() * rgb.size(0)
        count += rgb.size(0)

    return total_loss / max(count, 1)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--crop-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("checkpoints_rgb_v7"),
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"],
    )
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--wide", action="store_true")
    parser.add_argument("--deep", action="store_true")
    parser.add_argument("--perceptual", action="store_true")
    parser.add_argument("--perceptual-weight", type=float, default=0.05)
    parser.add_argument("--fdfef", action="store_true",
                        help="Batch 1: FDFEF 频域增强。")
    parser.add_argument("--ssm", action="store_true",
                        help="Batch 3: SSM 状态空间模型。")
    parser.add_argument("--ssm-d-state", type=int, default=16)
    parser.add_argument("--ssm-expand", type=int, default=2)
    parser.add_argument("--ssm-unidirectional", action="store_true",
                        help="SSM 只用单向扫描。")
    args = parser.parse_args()

    set_seed(42)
    device = get_device(args.device)

    print("=" * 78)
    print(f"Device       : {device}")
    if device.type == "cuda":
        print(f"GPU          : {torch.cuda.get_device_name(0)}")
        torch.backends.cudnn.benchmark = True
    print(f"Output dir   : {args.output}")
    print(f"Epochs       : {args.epochs}")
    print(f"Batch size   : {args.batch_size}")
    print(f"Learning rate: {args.lr}")
    print(f"AMP          : {args.amp}")
    print(f"Wide         : {args.wide}")
    print(f"Deep         : {args.deep}")
    print(f"Perceptual   : {args.perceptual} (weight={args.perceptual_weight})")
    print(f"FDFEF        : {args.fdfef}")
    print(f"SSM          : {args.ssm}")
    if args.ssm:
        print(f"  d_state    : {args.ssm_d_state}")
        print(f"  expand     : {args.ssm_expand}")
        print(f"  bidir      : {not args.ssm_unidirectional}")
    print("=" * 78)

    train_set = RGBTargetDataset(args.root, 1, 601, args.crop_size, training=True)
    val_set = RGBTargetDataset(args.root, 602, 733, args.crop_size, training=False)

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
    )

    model = RGBEnhancerV7(
        wide=args.wide,
        deep=args.deep,
        use_fdfef=args.fdfef,
        use_ssm=args.ssm,
        ssm_d_state=args.ssm_d_state,
        ssm_expand=args.ssm_expand,
        ssm_bidirectional=not args.ssm_unidirectional,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model params : {n_params / 1e6:.2f} M")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=1e-4,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5, min_lr=1e-6,
    )

    perceptual = None
    if args.perceptual:
        if not HAS_TORCHVISION:
            raise RuntimeError("torchvision is required for --perceptual")
        perceptual = PerceptualLoss(device).to(device)
        print("[info] Perceptual loss enabled (VGG16)")

    args.output.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")

    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(
            model, train_loader, optimizer, device,
            perceptual=perceptual,
            perceptual_weight=args.perceptual_weight,
            use_amp=args.amp,
        )
        val_loss = run_epoch(
            model, val_loader, None, device,
            perceptual=None,
            use_amp=False,
        )

        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch:03d}/{args.epochs} "
            f"train={train_loss:.5f} val={val_loss:.5f} "
            f"lr={current_lr:.2e}"
        )

        state = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "train_loss": train_loss,
            "val_loss": val_loss,
            "wide": args.wide,
            "deep": args.deep,
            "perceptual": args.perceptual,
            "fdfef": args.fdfef,
            "ssm": args.ssm,
            "ssm_d_state": args.ssm_d_state,
            "ssm_expand": args.ssm_expand,
            "ssm_bidirectional": not args.ssm_unidirectional,
        }
        torch.save(state, args.output / "last.pt")

        if val_loss < best_val:
            best_val = val_loss
            torch.save(state, args.output / "best.pt")

        scheduler.step(val_loss)

    print()
    print(f"Training done. Best val loss: {best_val:.5f}")
    print(f"Checkpoints saved to: {args.output.resolve()}")


if __name__ == "__main__":
    main()