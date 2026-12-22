"""GPU training on enhance_dataset/ with the *same* architecture, loss and
training loop as train_rgb_v7.py (imported, not copied, so the checkpoints stay
bit-compatible with checkpoints_rgb_v7_*).

Differences vs train_enh_cpu.py: cuda device, pinned memory, cudnn benchmark,
optional AMP, batch/crop/worker defaults suited to a 24 GB card.

    python train_enh_gpu.py --epochs 50 --crop-size 256 --batch-size 32 \
        --workers 12 --wide --deep --perceptual --fdfef --ssm \
        --output /root/autodl-tmp/checkpoints_enh_gpu_v1

Resumable: pass --resume to continue from <output>/last.pt.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
try:
    from torchvision.ops import deform_conv2d
except ImportError:  # pragma: no cover - torchvision is already required by LPIPS
    deform_conv2d = None

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import train_rgb_v7 as v7  # noqa: E402  (identical model / loss / loop)
try:
    from dataset_enhance import EnhancePairs  # noqa: E402
except ImportError:  # local layout: dataset_enhance.py lives in D:/RDK/scripts
    sys.path.insert(0, str(ROOT.parents[1] / "scripts"))
    from dataset_enhance import EnhancePairs  # noqa: E402


class EvalPairs(Dataset):
    """Deterministic eval view: resize short side to `size`, centre crop."""

    def __init__(self, root: Path, split: str, size: int, source=None):
        self.base = EnhancePairs(root, split, crop=None, augment=False, source=source)
        self.size = size

    def __len__(self):
        return len(self.base)

    def _prep(self, p: Path) -> np.ndarray:
        im = Image.open(p).convert("RGB")
        w, h = im.size
        s = self.size / min(w, h)
        if s < 1.0:
            im = im.resize((max(self.size, int(round(w * s))),
                            max(self.size, int(round(h * s)))), Image.Resampling.BICUBIC)
        w, h = im.size
        left, top = (w - self.size) // 2, (h - self.size) // 2
        return np.asarray(im.crop((left, top, left + self.size, top + self.size)))

    def __getitem__(self, i):
        name = self.base.names[i]
        a = self._prep(self.base.root / "input" / name)
        b = self._prep(self.base.root / "target" / name)
        return (torch.from_numpy(a.transpose(2, 0, 1).astype(np.float32) / 255.0),
                torch.from_numpy(b.transpose(2, 0, 1).astype(np.float32) / 255.0))


class Limit(Dataset):
    """Deterministic prefix subset (benchmark only)."""

    def __init__(self, ds: Dataset, n: int):
        self.ds, self.n = ds, min(n, len(ds))

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return self.ds[i]


class StratifiedSubset(Dataset):
    """Seed-fixed random subset that keeps every source represented.

    Replaces the old behaviour of --samples-per-epoch, which wrapped the sorted
    dataset in Limit() and therefore always took the first N files.  Because
    filenames sort alphabetically by source (euvp_dark, euvp_in, ..., video),
    any N <= 4414 trained on euvp_dark alone and silently dropped UIEB/coral.
    Quotas are proportional to the source counts, at least one per source.
    """

    def __init__(self, ds: Dataset, n: int, seed: int = 42):
        names = _ds_names(ds)
        n = min(int(n), len(names))
        srcs = np.array([nm.split("__", 1)[0] for nm in names])
        uniq, counts = np.unique(srcs, return_counts=True)
        rng = np.random.default_rng(seed)
        if n >= len(names):
            idx = np.arange(len(names))
        elif n < len(uniq):
            chosen = rng.choice(len(uniq), size=n, replace=False)
            idx = np.array([int(np.where(srcs == uniq[j])[0][0]) for j in chosen])
        else:
            raw = counts / counts.sum() * n
            quota = np.maximum(1, np.floor(raw).astype(int))
            while quota.sum() > n:
                j = int(np.argmax(quota - raw))
                quota[j] -= 1
            rem = n - int(quota.sum())
            if rem > 0:
                order = np.argsort(-(raw - np.floor(raw)))
                for j in order[:rem]:
                    quota[j] += 1
            idx = []
            for s_, k in zip(uniq, quota):
                pool = np.where(srcs == s_)[0]
                idx.extend(rng.choice(pool, size=int(min(k, len(pool))),
                                      replace=False).tolist())
            idx = np.array(sorted(idx))
        self.ds, self.idx = ds, idx
        self.names = [names[i] for i in idx]

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        return self.ds[int(self.idx[i])]


class PhysSynthPairs(Dataset):
    """P1: physically re-degraded paired augmentation (forward model only).

    With probability `frac`, the degraded input of a training pair is replaced by
    a synthetic one generated from the clean target J with the underwater image
    formation model
        I = t * J + (1 - t_b) * A,     t_c = exp(-beta_c * d),
    where A is the water background light, beta_c per-channel attenuation and d
    a smooth depth field.  Nothing is estimated from the input, no physics loss
    is added and the target stays J; the network only sees a wider physical
    degradation distribution during training.

    mode="phys": per-image random A, per-channel beta (red attenuated most),
                 independent backscatter beta_b and a random smooth depth field.
    mode="ctrl": one fixed parameter set (A, beta, beta_b) and one fixed vertical
                 depth ramp for every augmented sample, i.e. the augmentation
                 without the per-image physical diversity.
    """

    FIXED_A = np.array([0.72, 0.85, 0.88], dtype=np.float32)
    FIXED_BETA = np.array([0.55, 0.35, 0.25], dtype=np.float32)
    FIXED_BETA_B = np.array([0.55, 0.35, 0.25], dtype=np.float32)

    def __init__(self, ds: Dataset, frac: float = 0.3, mode: str = "phys",
                 seed: int | None = None):
        if mode not in ("phys", "ctrl"):
            raise ValueError(f"unknown PhysSynthPairs mode {mode!r}")
        self.ds = ds
        self.frac = float(frac)
        self.mode = mode
        self.seed = seed
        self.names = getattr(ds, "names", [])

    def __len__(self):
        return len(self.ds)

    @staticmethod
    def _smooth_depth(rng, h: int, w: int) -> np.ndarray:
        g = int(rng.randint(3, 7))
        base = rng.random((g, g)).astype(np.float32)
        z = torch.from_numpy(base)[None, None]
        d = F.interpolate(z, size=(h, w), mode="bicubic",
                          align_corners=False)[0, 0].numpy()
        d = (d - d.min()) / (d.max() - d.min() + 1e-6)
        return 0.05 + 0.95 * d

    def _degrade(self, gt: np.ndarray, rng) -> np.ndarray:
        h, w = gt.shape[:2]
        if self.mode == "ctrl":
            A = self.FIXED_A
            beta = self.FIXED_BETA
            beta_b = self.FIXED_BETA_B
            d = np.linspace(0.05, 1.0, h, dtype=np.float32)[:, None]
            d = np.broadcast_to(d, (h, w))
        else:
            a0 = rng.uniform(0.55, 0.95)
            tint = np.array([rng.uniform(0.45, 0.95), rng.uniform(0.80, 1.00),
                             rng.uniform(0.85, 1.00)], dtype=np.float32)
            A = np.clip(a0 * tint, 0.0, 1.0).astype(np.float32)
            b0 = float(np.exp(rng.uniform(np.log(0.15), np.log(1.3))))
            beta = np.array([b0 * rng.uniform(1.2, 2.4), b0 * rng.uniform(0.7, 1.2),
                             b0 * rng.uniform(0.5, 1.0)], dtype=np.float32)
            beta_b = beta * np.float32(rng.uniform(0.8, 1.3))
            d = self._smooth_depth(rng, h, w)
        d = np.asarray(d, dtype=np.float32)
        t = np.exp(-beta[:, None, None] * d[None])
        tb = np.exp(-beta_b[:, None, None] * d[None])
        a = A[:, None, None]
        out = t * gt.transpose(2, 0, 1) + (1.0 - tb) * a
        return np.clip(out.transpose(1, 2, 0), 0.0, 1.0).astype(np.float32)

    def __getitem__(self, i):
        rgb, gt = self.ds[i]
        if np.random.rand() < self.frac:
            gt_np = gt.numpy().transpose(1, 2, 0)
            deg = self._degrade(gt_np, np.random)
            rgb = torch.from_numpy(deg).permute(2, 0, 1).contiguous()
        return rgb, gt


def progress(loader, log_every: int, tag: str = ""):
    total = len(loader)
    t0 = time.time()
    for i, batch in enumerate(loader, 1):
        if log_every and i % log_every == 0:
            el = time.time() - t0
            print(f"  {tag}{i}/{total}  {el/60:.1f}min  {el/i:.2f}s/it", flush=True)
        yield batch


# ---------------------------------------------------------------------------
# domain conditioning (stage 3, cheap version)
#
# Stage-0/1 measurements show the four domains need opposite colour corrections
# at the same time (EUVP-dark needs +29% chroma, EUVP-imagenet -12%, UIEB +22%
# contrast). One shared weight set cannot satisfy all of them, so instead of
# widening the network we give each source its own input/output affine
# (12 parameters per domain, <1% extra parameters, no change to the SSM cost).
# train_rgb_v7 is left untouched: the affine is a wrapper around it.
# ---------------------------------------------------------------------------

class DomainAffine(nn.Module):
    def __init__(self, net, n_dom: int):
        super().__init__()
        self.net = net
        self.n_dom = n_dom
        self.s_in = nn.Parameter(torch.ones(n_dom, 3))
        self.b_in = nn.Parameter(torch.zeros(n_dom, 3))
        self.s_out = nn.Parameter(torch.ones(n_dom, 3))
        self.b_out = nn.Parameter(torch.zeros(n_dom, 3))

    def forward(self, x, dom):
        si = self.s_in[dom].view(-1, 3, 1, 1)
        bi = self.b_in[dom].view(-1, 3, 1, 1)
        so = self.s_out[dom].view(-1, 3, 1, 1)
        bo = self.b_out[dom].view(-1, 3, 1, 1)
        return self.net(x * si + bi) * so + bo

    def colour_offsets(self):
        """per-domain (in_scale, in_bias, out_scale, out_bias) for inspection."""
        return {k: getattr(self, k).detach().cpu() for k in
                ("s_in", "b_in", "s_out", "b_out")}


def image_stats(x: torch.Tensor) -> torch.Tensor:
    """Three statistics that describe the *degradation*, not the scene identity.

    Mean luma, mean chroma (distance from grey) and luma contrast. These are the
    same three axes that separate the domains in the failure analysis, but they
    are computed from the image itself, so inference needs no domain label.
    """
    r, g, b = x[:, 0], x[:, 1], x[:, 2]
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    chroma = (x - luma.unsqueeze(1)).abs().mean(dim=(1, 2, 3))
    return torch.stack([luma.mean(dim=(1, 2)), chroma, luma.std(dim=(1, 2))], dim=1)


class AdaptiveAffine(nn.Module):
    """Per-image colour affine whose 12 numbers are *predicted*, not looked up.

    DomainAffine gives each source its own 12-parameter row; that works (+0.88 dB)
    but collapses when the domain id is wrong (-1.99 dB), because it learned a
    lookup table rather than a rule. Here a 268-parameter MLP reads three
    statistics of the input and emits the same 12 numbers, so the conditioning
    signal is always available at test time and cannot be mis-supplied.

    The last layer starts at zero, so the wrapper is exactly identity until it
    learns something - warm start stays comparable to the unwrapped baseline.
    """

    def __init__(self, net, hidden: int = 16):
        super().__init__()
        self.net = net
        self.mlp = nn.Sequential(
            nn.Linear(3, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, 12),
        )
        # tiny-but-nonzero last layer: exactly-zero weights would block the
        # gradient to the first layer (dL/dh = dL/dp @ W = 0), leaving the
        # stats->affine mapping stuck at its random init. 1e-3 keeps the
        # wrapper within ~0.05% of identity while staying trainable end to end.
        nn.init.normal_(self.mlp[-1].weight, std=1e-3)
        nn.init.zeros_(self.mlp[-1].bias)
        # rough operating range of the three statistics on this dataset
        self.register_buffer("mu", torch.tensor([0.35, 0.10, 0.12]))
        self.register_buffer("sd", torch.tensor([0.20, 0.05, 0.10]))

    def forward(self, x):
        p = self.mlp((image_stats(x) - self.mu) / self.sd)
        si = 1.0 + 0.5 * torch.tanh(p[:, 0:3]).view(-1, 3, 1, 1)
        bi = 0.2 * torch.tanh(p[:, 3:6]).view(-1, 3, 1, 1)
        so = 1.0 + 0.5 * torch.tanh(p[:, 6:9]).view(-1, 3, 1, 1)
        bo = 0.2 * torch.tanh(p[:, 9:12]).view(-1, 3, 1, 1)
        return self.net(x * si + bi) * so + bo

    @torch.no_grad()
    def affine_of(self, x):
        """Inspectable (scale_in, bias_in, scale_out, bias_out) for a batch."""
        p = self.mlp((image_stats(x) - self.mu) / self.sd)
        return (1.0 + 0.5 * torch.tanh(p[:, 0:3]),
                0.2 * torch.tanh(p[:, 3:6]),
                1.0 + 0.5 * torch.tanh(p[:, 6:9]),
                0.2 * torch.tanh(p[:, 9:12]))


# ---------------------------------------------------------------------------
# E2: physical head.  The base net still proposes J, but J has to survive a
# round trip through the revised underwater formation model
#       I = J * t + (1 - t_b) * A
# whose parameters are predicted from the input (t, t_b) or read off its
# statistics (A).  The reconstruction loss then restricts the output to the
# physically admissible family instead of letting the net invent any colour.
# ---------------------------------------------------------------------------
def estimate_background_light(x: torch.Tensor) -> torch.Tensor:
    """Veiling light per channel from input statistics only (no ground truth).

    Same convention as Mamba-UIE's get_A: R is essentially zero -- fitting
    I = J t + A (1 - t) on this dataset gives A_R ~ 0.02 -- while G/B use a
    mean+std line calibrated on 0..255 values.
    """
    v = x.detach().float() * 255.0
    a_g = 1.13 * v[:, 1].mean(dim=(1, 2)) + 1.11 * v[:, 1].std(dim=(1, 2)) - 25.6
    a_b = 1.13 * v[:, 2].mean(dim=(1, 2)) + 1.11 * v[:, 2].std(dim=(1, 2)) - 25.6
    a_r = torch.zeros_like(a_g)
    a = torch.stack([a_r, a_g, a_b], dim=1)
    return (a.clamp(5.0, 250.0) / 255.0).view(-1, 3, 1, 1)


class PhysLite(nn.Module):
    """Physically admissible output head.

    t  : per-channel transmission, factored into a per-image global logit g
         (the "how much colour gain does this image need" handle, 1/t) plus a
         zero-initialised per-pixel residual m.  The global part is the piece
         the previous arms were missing: it is one well-conditioned number per
         channel instead of something buried in a 12-parameter MLP.
    t_b: backscatter transmission, starts at 1 (no veil), free to move.
    A  : estimated from the input statistics, never learned, never from GT.

    At init t ~ 1, t_b ~ 1, so I_rec ~ J: training starts from identity and can
    only leave the physical family by paying the reconstruction loss.
    """

    def __init__(self, net, ch: int = 24, t_lo: float = 0.1, t_hi: float = 1.0,
                 a_learn: bool = False, a_range: float = 30.0,
                 perpix: bool = False):
        super().__init__()
        self.net = net
        self.t_lo, self.t_hi = float(t_lo), float(t_hi)
        # perpix: drop the per-image scalar logit path.  On E2c/C the only
        # channel that ever moved was R (t_R ~ 0.57, within-image std 0.14)
        # while t_G = t_B = 1.000 exactly -- the sigmoid(6.0) init sits at the
        # t_hi boundary with gradient ~2.5e-3, so G/B never learned even though
        # the paired oracle fit says they need t ~ 0.73.  Here the whole map is
        # spatial, pinned near identity with a non-saturated bias (4.0 ->
        # t ~ 0.98, grad 7x larger), and the global context comes from a pooled
        # feature added into the spatial branch instead of a 3-number head.
        self.perpix = bool(perpix)
        # A was fixed to Mamba-UIE's analytic line (A_R ~ 0, G/B from mean+std).
        # The E2 probe showed that line is ~2x too high in G/B, so t and A sit in
        # a redundant, wrong corner.  a_learn lets the coefficients move: A stays
        # a function of the input statistics (never of the GT), plus a residual
        # that is exactly zero at init, so step 0 reproduces the old behaviour.
        self.a_learn = bool(a_learn)
        self.a_range = float(a_range)
        if self.a_learn:
            self.da = nn.Linear(6, 3)
            nn.init.zeros_(self.da.weight)
            nn.init.zeros_(self.da.bias)
        self.trunk = nn.Sequential(
            nn.Conv2d(3, ch, 3, 2, 1), nn.GroupNorm(4, ch), nn.SiLU(inplace=True),
            nn.Conv2d(ch, 2 * ch, 3, 2, 1), nn.GroupNorm(4, 2 * ch),
            nn.SiLU(inplace=True),
        )
        self.g = None if self.perpix else nn.Linear(2 * ch, 3)   # per-image logit
        if self.perpix:
            self.ctx = nn.Linear(2 * ch, 2 * ch)                 # pooled context
            nn.init.zeros_(self.ctx.weight)
            nn.init.zeros_(self.ctx.bias)
        self.m = nn.Sequential(                # per-pixel logit map
            nn.Conv2d(2 * ch, ch, 3, 1, 1), nn.SiLU(inplace=True),
            nn.Conv2d(ch, 3, 3, 1, 1),
        )
        self.tb = nn.Sequential(
            nn.Conv2d(2 * ch, ch, 3, 1, 1), nn.SiLU(inplace=True),
            nn.Conv2d(ch, 3, 3, 1, 1),
        )
        # tiny-but-nonzero: exactly-zero weights would block the gradient to the
        # shared trunk (dL/dh = dL/dp @ W = 0) and leave it dead for a step.
        if self.g is not None:
            nn.init.normal_(self.g.weight, std=1e-3)
            nn.init.constant_(self.g.bias, 6.0)    # sigmoid(6) -> t ~ t_hi -> gain 1
        nn.init.normal_(self.m[-1].weight, std=1e-3)
        if self.perpix:
            nn.init.constant_(self.m[-1].bias, 4.0)   # t ~ 0.98, not saturated
        else:
            nn.init.zeros_(self.m[-1].bias)           # no per-pixel deviation
        nn.init.normal_(self.tb[-1].weight, std=1e-3)
        nn.init.constant_(self.tb[-1].bias, 6.0)   # t_b ~ 1 -> almost no veil

    def _phys(self, x: torch.Tensor):
        f = self.trunk(x)
        if self.perpix:
            c = self.ctx(f.mean(dim=(2, 3)))
            m = self.m(f + c[..., None, None])
            m = F.interpolate(m, size=x.shape[-2:], mode="bilinear",
                              align_corners=False)
            t = self.t_lo + (self.t_hi - self.t_lo) * torch.sigmoid(m)
        else:
            g = self.g(f.mean(dim=(2, 3))).view(-1, 3, 1, 1)
            m = self.m(f)
            m = F.interpolate(m, size=x.shape[-2:], mode="bilinear",
                              align_corners=False)
            t = self.t_lo + (self.t_hi - self.t_lo) * torch.sigmoid(g + m)
        tb = self.tb(f)
        tb = F.interpolate(tb, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return t, torch.sigmoid(tb)

    def _background(self, x: torch.Tensor):
        """A(c) from the input statistics only; optionally with a learned residual."""
        if not self.a_learn:
            return estimate_background_light(x)
        v = x.detach().float() * 255.0
        mu = v.mean(dim=(2, 3))
        sd = v.std(dim=(2, 3))
        a = torch.stack([
            torch.full_like(mu[:, 0], 5.0),
            1.13 * mu[:, 1] + 1.11 * sd[:, 1] - 25.6,
            1.13 * mu[:, 2] + 1.11 * sd[:, 2] - 25.6,
        ], dim=1)
        a = a + self.a_range * torch.tanh(self.da(torch.cat([mu, sd], dim=1)))
        return (a.clamp(1.0, 250.0) / 255.0).view(-1, 3, 1, 1)

    def forward(self, x, dom=None, mp=None, return_phys: bool = False):
        j = self.net(x)
        if not return_phys:
            return j
        t, tb = self._phys(x)
        return j, t, tb, self._background(x)


class FineSSMLite(nn.Module):
    """FineSSM: low-resolution dual-branch SSM head (no physical parameters).

    Degradation branch
        downsample input to a fixed GxG token grid (G=16 -> 16x16 cells, each cell
        covers 16x16 pixels at 256 training crop), conv stem + SimpleSSM over the
        grid -> per-cell degradation feature map U [B, C, G, G].
    Colour recovery branch
        fuse input features, U and a low-res view of the base output, run a second
        SimpleSSM over the same grid, and predict a *full 3x3 matrix + bias* colour
        affine per cell (12 numbers, cf. probe_dense_color_diag_aff12.py), plus an
        optional small low-res RGB residual.
    Initialisation
        Last layer weight std 1e-3, bias zero -> M = I, b = 0, residual = 0, so at
        step 0 the wrapper is exactly the bare backbone.  Different from PhysLite,
        U is a free degradation representation: no transmission/veil-light
        decomposition and no reconstruction penalty.
    """

    def __init__(self, net, ch: int = 48, grid: int = 16, d_state: int = 16,
                 expand: int = 1, use_res: bool = True,
                 use_deg: bool = True, use_full: bool = True,
                 use_dcn: bool = False, use_freq: bool = False,
                 use_gate: bool = False, use_fadapter: bool = False,
                 fadapter_ctrl: bool = False,
                 fadapter_spatial: bool = False,
                 use_hybrid: bool = False, hybrid_mode: str = "seq",
                 use_dcnres: bool = False):
        super().__init__()
        if ch % 8:
            raise ValueError(f"FineSSMLite ch must be divisible by 8, got {ch}")
        if (use_dcn or use_hybrid or use_dcnres) and deform_conv2d is None:
            raise RuntimeError("--finessm-dcn/--finessm-hybrid/--finessm-dcnres needs "
                               "torchvision.ops.deform_conv2d")
        if use_hybrid and use_dcn:
            raise ValueError("use_hybrid already includes the DCN branch; do not "
                             "pass use_dcn as well")
        if use_dcnres and (use_dcn or use_hybrid or use_freq or use_gate
                           or use_fadapter):
            raise ValueError("use_dcnres is a small residual adapter on the frozen "
                             "NORES head; do not combine it with dcn/hybrid/freq/gate/"
                             "fadapter")
        if hybrid_mode not in ("seq", "dcn_first", "par"):
            raise ValueError(f"unknown hybrid_mode {hybrid_mode!r}")
        if use_gate and use_dcn:
            raise ValueError("use_gate is only defined for the colour-affine path")
        if fadapter_spatial and not use_fadapter:
            raise ValueError("fadapter_spatial requires use_fadapter")
        if use_fadapter and (use_dcn or use_freq or use_gate or use_hybrid):
            raise ValueError("freq residual adapter is an additive global branch on "
                             "top of the plain NORES FineSSM head; do not combine "
                             "with dcn/hybrid/freq/gate")
        self.net = net
        self.ch = int(ch)
        self.grid = int(grid)
        self.use_res = (bool(use_res) and not bool(use_dcn)
                        and not bool(use_fadapter) and not bool(use_hybrid)
                        and not bool(use_dcnres))
        self.use_deg = bool(use_deg)
        self.use_full = True if (use_fadapter or use_hybrid) else bool(use_full)
        self.use_dcn = bool(use_dcn)
        self.use_hybrid = bool(use_hybrid)
        self.hybrid_mode = str(hybrid_mode)
        self.use_dcnres = bool(use_dcnres)
        self.use_freq = bool(use_freq)
        self.use_gate = bool(use_gate)
        self.use_fadapter = bool(use_fadapter)
        self.fadapter_ctrl = bool(fadapter_ctrl)
        self.fadapter_spatial = bool(fadapter_spatial)
        self.stem_size = 4 * self.grid        # two stride-2 convs -> grid x grid
        g = 8

        self.deg_stem = nn.Sequential(
            nn.Conv2d(3, ch, 3, 2, 1), nn.GroupNorm(g, ch), nn.SiLU(inplace=True),
            nn.Conv2d(ch, ch, 3, 2, 1), nn.GroupNorm(g, ch), nn.SiLU(inplace=True),
        )
        self.out_stem = nn.Sequential(
            nn.Conv2d(3, ch, 3, 2, 1), nn.GroupNorm(g, ch), nn.SiLU(inplace=True),
            nn.Conv2d(ch, ch, 3, 2, 1), nn.GroupNorm(g, ch), nn.SiLU(inplace=True),
        )
        if self.use_deg:
            self.deg_pos = nn.Parameter(torch.randn(1, ch, self.grid, self.grid) * 0.02)
            self.deg_ssm = v7.SimpleSSM(ch, d_state=d_state, expand=expand,
                                        bidirectional=True)
            self.deg_norm = nn.GroupNorm(g, ch)

        fuse_in = (3 if self.use_deg else 2) * ch
        self.fuse = nn.Sequential(
            nn.Conv2d(fuse_in, ch, 1), nn.GroupNorm(g, ch), nn.SiLU(inplace=True),
        )
        self.col_pos = nn.Parameter(torch.randn(1, ch, self.grid, self.grid) * 0.02)
        self.col_ssm = v7.SimpleSSM(ch, d_state=d_state, expand=expand,
                                    bidirectional=True)
        self.col_norm = nn.GroupNorm(g, ch)
        affine_ch = 12 if self.use_full else 6      # full 3x3+bias vs diagonal only
        if self.use_dcn:
            # per-cell offsets (3x3 taps * (dy,dx) = 18) + per-tap mask (9)
            out_ch = 18 + 9
        elif self.use_hybrid:
            # affine 3x3+bias (12) + DCN offsets/mask (27)
            out_ch = affine_ch + 18 + 9
        else:
            out_ch = affine_ch + (3 if self.use_res else 0)
        self.col_head = nn.Sequential(
            nn.Conv2d(ch, ch, 3, 1, 1), nn.SiLU(inplace=True),
            nn.Conv2d(ch, out_ch, 3, 1, 1),
        )
        # identity at init: M=I, b=0, residual=0.  For DCN the offsets are very
        # sensitive (0.02 px already moves a 0.1 level at an edge), so use exact
        # zero head -> zero offsets + unit mask at step 0; the final conv still
        # gets a nonzero weight gradient and moves from step 1.
        if self.use_dcn or self.use_hybrid:
            nn.init.zeros_(self.col_head[-1].weight)
        else:
            nn.init.normal_(self.col_head[-1].weight, std=1e-3)
        nn.init.zeros_(self.col_head[-1].bias)
        if self.use_dcn or self.use_hybrid:
            # static 3x3 kernel, initialised to the centre identity so that
            # zero offsets + unit mask reproduce the base output exactly.
            self.dcn_weight = nn.Parameter(torch.zeros(3, 3, 3, 3))
            with torch.no_grad():
                for c in range(3):
                    self.dcn_weight[c, c, 1, 1] = 1.0
        if self.use_freq:
            # v2 direction 1: log-magnitude spectrum -> 16x16 -> 1x1 projection,
            # added to the spatial deg_stem feature before the degradation SSM;
            # cos/sin of the phase spectrum is a lightweight auxiliary feature
            # added to the colour-branch fusion output (not into U).
            self.freq_proj = nn.Conv2d(3, ch, 1)
            nn.init.normal_(self.freq_proj.weight, std=0.02)
            nn.init.zeros_(self.freq_proj.bias)
            self.phase_proj = nn.Conv2d(6, ch, 1)
            nn.init.normal_(self.phase_proj.weight, std=0.02)
            nn.init.zeros_(self.phase_proj.bias)
        if self.use_gate:
            # v2 direction 2: degradation-guided per-cell attention gate.
            # sigmoid(0)=0.5 -> 0.5+g = 1.0 exactly at init (uniform NORES).
            self.deg_gate = nn.Conv2d(ch, 1, 1)
            nn.init.zeros_(self.deg_gate.weight)
            nn.init.zeros_(self.deg_gate.bias)
        if self.use_fadapter:
            # Narrow frequency residual adapter (F2): frozen NORES base + a tiny
            # global 3x3+bias residual predicted from a 12-d log-magnitude
            # descriptor.  Zero-init residual -> step 0 equals NORES exactly.
            self.register_buffer("fadapter_mean", torch.zeros(12))
            self.register_buffer("fadapter_std", torch.ones(12))
            self.fadapter_gate = nn.Sequential(
                nn.Linear(12, 32), nn.SiLU(inplace=True),
                nn.Linear(32, 32), nn.SiLU(inplace=True),
                nn.Linear(32, 1),
            )
            nn.init.zeros_(self.fadapter_gate[-1].weight)
            nn.init.zeros_(self.fadapter_gate[-1].bias)
            if self.fadapter_spatial:
                # F3: frequency-conditioned 16x16 per-cell bias residual.
                # Descriptor -> conditioning vector, broadcast over the grid and
                # combined with a learned per-cell embedding, then a small conv
                # generator emits one 3-channel bias per cell.  Zero-init output
                # layer -> exactly identity on top of the frozen NORES output.
                self.fad_cond = nn.Sequential(
                    nn.Linear(12, 64), nn.SiLU(inplace=True),
                    nn.Linear(64, 64), nn.SiLU(inplace=True),
                    nn.Linear(64, 16),
                )
                self.fad_pos = nn.Parameter(
                    torch.randn(1, 16, self.grid, self.grid) * 0.02)
                self.fad_conv = nn.Sequential(
                    nn.Conv2d(32, 32, 3, padding=1), nn.SiLU(inplace=True),
                    nn.Conv2d(32, 3, 1),
                )
                nn.init.zeros_(self.fad_conv[-1].weight)
                nn.init.zeros_(self.fad_conv[-1].bias)
            else:
                self.fadapter_res = nn.Sequential(
                    nn.Linear(12, 32), nn.SiLU(inplace=True),
                    nn.Linear(32, 32), nn.SiLU(inplace=True),
                    nn.Linear(32, 12),
                )
                nn.init.zeros_(self.fadapter_res[-1].weight)
                nn.init.zeros_(self.fadapter_res[-1].bias)
        if self.use_dcnres:
            # P0-B: lightweight deformable-conv *residual* adapter on top of the
            # frozen NORES output.  A small conv head reads the frozen deg_stem
            # features of the input (U is NOT used) and predicts per-cell offsets
            # (limited to +-2 px) and per-tap masks; the deformable 3x3 conv (core
            # initialised to the centre identity) produces a residual of at most
            # 0.1*tanh(.) relative to the NORES output.  Zero-init head -> step 0
            # is exactly the frozen NORES output.
            hid = 24
            self.drn_head = nn.Sequential(
                nn.Conv2d(ch, hid, 1), nn.SiLU(inplace=True),
                nn.Conv2d(hid, hid, 3, padding=1), nn.SiLU(inplace=True),
                nn.Conv2d(hid, 27, 1),
            )
            nn.init.zeros_(self.drn_head[-1].weight)
            nn.init.zeros_(self.drn_head[-1].bias)
            self.dcnr_weight = nn.Parameter(torch.zeros(3, 3, 3, 3))
            with torch.no_grad():
                for c in range(3):
                    self.dcnr_weight[c, c, 1, 1] = 1.0
            self.dcnr_scale = 0.1
            self.dcnr_max_off = 2.0
            self.last_dcn_res = None

    def freq_descriptor(self, x: torch.Tensor) -> torch.Tensor:
        """12-d global log-magnitude descriptor (no phase): B,12.

        low-band mean per channel (3), high-band mean per channel (3),
        low-band chroma differences R-G/B-G (2), high/low ratio per channel (3),
        global luma mean (1).  Bands split at radial frequency 0.25 cyc/sample.
        """
        xs = F.interpolate(x.float(), size=(64, 64), mode="bilinear",
                           align_corners=False)
        spec = torch.fft.rfft2(xs, norm="ortho")
        logmag = torch.log1p(torch.abs(spec))                 # B,3,64,33
        fy = torch.fft.fftfreq(64, device=x.device, dtype=torch.float32)
        fx = torch.fft.rfftfreq(64, device=x.device, dtype=torch.float32)
        r = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
        low_mask = (r < 0.25).float()[None, None]
        high_mask = 1.0 - low_mask
        low = (logmag * low_mask).mean(dim=(2, 3)) / (low_mask.mean() + 1e-6)
        high = (logmag * high_mask).mean(dim=(2, 3)) / (high_mask.mean() + 1e-6)
        low_chroma = torch.stack([low[:, 0] - low[:, 1],
                                  low[:, 2] - low[:, 1]], dim=1)
        ratio = high / (low.abs() + 1e-3)
        luma = xs.mean(dim=(1, 2, 3), keepdim=False).unsqueeze(1)
        return torch.cat([low, high, low_chroma, ratio, luma], dim=1).float()

    def _fad_descriptor(self, x: torch.Tensor) -> torch.Tensor:
        """Normalised 12-d frequency descriptor (rolled/zeroed for the control)."""
        b = x.shape[0]
        d = self.freq_descriptor(x)
        if self.fadapter_ctrl:
            if self.training:
                d = torch.roll(d, shifts=1, dims=0) if b > 1 else torch.zeros_like(d)
                d = (d - self.fadapter_mean) / (self.fadapter_std + 1e-6)
            else:
                # uninformative neutral descriptor (training-mean) at eval
                d = torch.zeros((b, 12), device=x.device, dtype=torch.float32)
        else:
            d = (d - self.fadapter_mean) / (self.fadapter_std + 1e-6)
        return d

    def fadapter_params(self, x: torch.Tensor):
        """Per-image gate g [B], residual dM [B,3,3], db [B,3] (global adapter)."""
        if self.fadapter_spatial:
            raise RuntimeError("fadapter_params() is the global adapter; use "
                               "fadapter_spatial_bias() for the 16x16 variant")
        b = x.shape[0]
        d = self._fad_descriptor(x)
        g = torch.sigmoid(self.fadapter_gate(d).float()).view(b)
        raw = self.fadapter_res(d).float()
        dM = 0.8 * torch.tanh(raw[:, :9]).view(b, 3, 3)
        db = 0.3 * torch.tanh(raw[:, 9:12])
        return g, dM, db

    def fadapter_spatial_bias(self, x: torch.Tensor):
        """Per-image gate g [B] and per-cell bias map db [B,3,G,G] (F3)."""
        if not self.fadapter_spatial:
            raise RuntimeError("fadapter_spatial_bias() needs fadapter_spatial=True")
        b = x.shape[0]
        d = self._fad_descriptor(x)
        g = torch.sigmoid(self.fadapter_gate(d).float()).view(b)
        c = self.fad_cond(d).float()                              # B,16
        cond = c[:, :, None, None].expand(-1, -1, self.grid, self.grid)
        pos = self.fad_pos.expand(b, -1, -1, -1).float()
        raw = self.fad_conv(torch.cat([pos, cond], dim=1)).float()  # B,3,G,G
        db = 0.3 * torch.tanh(raw)
        return g, db

    def fadapter_parameters(self):
        ps = [*self.fadapter_gate.parameters()]
        if self.fadapter_spatial:
            ps += [*self.fad_cond.parameters(), self.fad_pos,
                   *self.fad_conv.parameters()]
        else:
            ps += [*self.fadapter_res.parameters()]
        return ps

    def dcnres_parameters(self):
        return [*self.drn_head.parameters(), self.dcnr_weight]

    @torch.no_grad()
    def fit_fadapter_stats(self, loader, device, max_batches: int = 24):
        """Estimate fixed descriptor mean/std on a few train batches (CPU/GPU)."""
        s = torch.zeros(12, dtype=torch.float64, device=device)
        ss = torch.zeros(12, dtype=torch.float64, device=device)
        n = 0
        for i, batch in enumerate(loader):
            xb = batch[0].to(device)
            d = self.freq_descriptor(xb).double()
            s += d.sum(dim=0)
            ss += (d * d).sum(dim=0)
            n += d.shape[0]
            if i + 1 >= max_batches:
                break
        if n:
            mean = s / n
            var = (ss / n - mean * mean).clamp_min(1e-6)
            self.fadapter_mean.copy_(mean.float())
            self.fadapter_std.copy_(var.sqrt().float())
        print(f"[fadapter] stats from {n} train crops: "
              f"mean={self.fadapter_mean.tolist()} std={self.fadapter_std.tolist()}",
              flush=True)

    def _apply_fadapter(self, y0: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        if self.fadapter_spatial:
            g, bias = self.fadapter_spatial_bias(x)
            bias_up = F.interpolate(bias, size=y0.shape[-2:], mode="bilinear",
                                    align_corners=False)
            y = y0.float() + g[:, None, None, None] * bias_up
            return y.clamp(0.0, 1.0)
        g, dM, db = self.fadapter_params(x)
        eye = torch.eye(3, device=y0.device, dtype=torch.float32).unsqueeze(0)
        A = eye + g[:, None, None] * dM                 # B,3,3
        b = g[:, None] * db                             # B,3
        y = torch.einsum("bij,bjhw->bihw", A, y0.float()) + b[:, :, None, None]
        return y.clamp(0.0, 1.0)

    def _features(self, x: torch.Tensor, j: torch.Tensor):
        """Return colour feature c [B,ch,G,G] and degradation feature U (or None)."""
        size = self.stem_size
        xs = (x if x.shape[-2:] == (size, size) else
              F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False))
        js = F.interpolate(j, size=(size, size), mode="bilinear", align_corners=False)
        fs = self.deg_stem(xs)
        ph_feat = None
        if self.use_freq:
            spec = torch.fft.rfft2(xs.float(), norm="ortho")
            mag = torch.log1p(torch.abs(spec))                    # B,3,S,S/2+1
            mag_g = F.adaptive_avg_pool2d(mag, (self.grid, self.grid))
            fs = fs + self.freq_proj(mag_g).to(dtype=fs.dtype)
            ph = torch.angle(spec)
            ph_in = torch.cat([torch.cos(ph), torch.sin(ph)], dim=1)  # B,6,...
            ph_g = F.adaptive_avg_pool2d(ph_in, (self.grid, self.grid))
            ph_feat = self.phase_proj(ph_g)
        if self.use_deg:
            u = self.deg_norm(self.deg_ssm(fs + self.deg_pos))
            f_in = torch.cat([fs, u], dim=1)
        else:
            u = None
            f_in = fs
        fj = self.out_stem(js)
        f = self.fuse(torch.cat([f_in, fj], dim=1))
        if ph_feat is not None:
            f = f + ph_feat.to(dtype=f.dtype)
        c = self.col_norm(self.col_ssm(f + self.col_pos))
        return c, u

    def colour_feature(self, x: torch.Tensor, j: torch.Tensor) -> torch.Tensor:
        """Low-res SSM colour-branch feature c [B, ch, G, G]."""
        c, _ = self._features(x, j)
        return c

    def branch_params(self, x: torch.Tensor, j: torch.Tensor):
        """Return per-cell affine maps M [B,3,3,G,G], bias [B,3,G,G], res or None."""
        b, _, _, _ = x.shape
        c, u = self._features(x, j)
        p = self.col_head(c).float()
        gate = None
        if self.use_gate:
            if u is not None:
                gate = torch.sigmoid(self.deg_gate(u).float())   # B,1,G,G
            else:
                gate = torch.full((b, 1, self.grid, self.grid), 0.5,
                                  device=x.device, dtype=torch.float32)
        eye = torch.eye(3, device=x.device, dtype=torch.float32).view(1, 3, 3, 1, 1)
        if self.use_full:
            raw_m = p[:, :9].view(b, 3, 3, self.grid, self.grid)
            if gate is not None:
                raw_m = raw_m * (0.5 + gate).unsqueeze(1)
            M = eye + 0.8 * torch.tanh(raw_m)
            bias = 0.3 * torch.tanh(p[:, 9:12])
            res0 = 12
        else:
            raw_g = p[:, :3]
            if gate is not None:
                raw_g = raw_g * (0.5 + gate)
            gain = 1.0 + 0.8 * torch.tanh(raw_g)          # B,3,G,G
            M = torch.zeros(b, 3, 3, self.grid, self.grid,
                            device=x.device, dtype=torch.float32)
            for k in range(3):
                M[:, k, k] = gain[:, k]
            bias = 0.3 * torch.tanh(p[:, 3:6])
            res0 = 6
        res = (0.15 * torch.tanh(p[:, res0:res0 + 3])) if self.use_res else None
        return M, bias, res

    def _apply_affine(self, src: torch.Tensor, M: torch.Tensor,
                      bias: torch.Tensor) -> torch.Tensor:
        """Per-cell 3x3+bias affine on src [B,3,H,W] with M/bias [B,3,3,G,G]."""
        b, _, h, w = src.shape
        M_up = F.interpolate(M.flatten(0, 1), size=(h, w), mode="bilinear",
                             align_corners=False).view(b, 3, 3, h, w)
        bias_up = F.interpolate(bias, size=(h, w), mode="bilinear",
                                align_corners=False)
        x_f = src.permute(0, 2, 3, 1)
        out = torch.einsum("bhwj,bhwdj->bhwd", x_f,
                           M_up.permute(0, 3, 4, 1, 2))
        return out.permute(0, 3, 1, 2) + bias_up

    def _apply_dcn(self, src: torch.Tensor, raw_off: torch.Tensor,
                   raw_mask: torch.Tensor) -> torch.Tensor:
        """Deformable 3x3 conv with offsets/masks predicted on the grid."""
        b = src.shape[0]
        h, w = src.shape[-2:]
        G = self.grid
        off = 4.0 * torch.tanh(F.interpolate(
            raw_off.view(b, 18, G, G), size=(h, w), mode="bilinear",
            align_corners=False))
        mask = 2.0 * torch.sigmoid(F.interpolate(
            raw_mask.view(b, 9, G, G), size=(h, w), mode="bilinear",
            align_corners=False))
        return deform_conv2d(src, off, self.dcn_weight, bias=None,
                             stride=(1, 1), padding=(1, 1),
                             dilation=(1, 1), mask=mask)

    def forward(self, x, dom=None, mp=None):
        j = self.net(x)
        b, _, h, w = x.shape
        if self.use_hybrid:
            # Hybrid: per-cell 3x3+bias colour affine (NORES) + deformable 3x3
            # conv spatial branch, sharing the low-res SSM colour feature.
            c = self.colour_feature(x, j)
            p = self.col_head(c).float()
            G = self.grid
            eye = torch.eye(3, device=x.device, dtype=torch.float32).view(1, 3, 3, 1, 1)
            M = eye + 0.8 * torch.tanh(p[:, :9].view(b, 3, 3, G, G))
            bias = 0.3 * torch.tanh(p[:, 9:12])
            raw_off, raw_mask = p[:, 12:30], p[:, 30:39]
            jf = j.float()
            if self.hybrid_mode == "dcn_first":
                out = self._apply_affine(
                    self._apply_dcn(jf, raw_off, raw_mask), M, bias)
            elif self.hybrid_mode == "par":
                out = self._apply_affine(jf, M, bias) + \
                    self._apply_dcn(jf, raw_off, raw_mask) - jf
            else:
                out = self._apply_dcn(
                    self._apply_affine(jf, M, bias), raw_off, raw_mask)
            return out.clamp(0.0, 1.0)
        if self.use_dcn:
            c = self.colour_feature(x, j)
            p = self.col_head(c).float()
            raw_off = p[:, :18].view(b, 18, self.grid, self.grid)
            raw_mask = p[:, 18:27].view(b, 9, self.grid, self.grid)
            off = F.interpolate(raw_off, size=(h, w), mode="bilinear",
                                align_corners=False)
            off = 4.0 * torch.tanh(off)
            mask = F.interpolate(raw_mask, size=(h, w), mode="bilinear",
                                 align_corners=False)
            mask = 2.0 * torch.sigmoid(mask)   # 1 at raw=0 -> identity start
            out = deform_conv2d(j.float(), off, self.dcn_weight, bias=None,
                                stride=(1, 1), padding=(1, 1),
                                dilation=(1, 1), mask=mask)
            out = out.clamp(0.0, 1.0)
            return out
        M, bias, res = self.branch_params(x, j)
        M_up = F.interpolate(M.flatten(0, 1), size=(h, w), mode="bilinear",
                             align_corners=False).view(b, 3, 3, h, w)
        bias_up = F.interpolate(bias, size=(h, w), mode="bilinear",
                                align_corners=False)
        jf = j.float()
        x_f = jf.permute(0, 2, 3, 1)              # B,H,W,3
        out = torch.einsum("bhwj,bhwdj->bhwd", x_f,
                           M_up.permute(0, 3, 4, 1, 2))
        out = out.permute(0, 3, 1, 2) + bias_up
        if res is not None:
            out = out + F.interpolate(res, size=(h, w), mode="bilinear",
                                      align_corners=False)
        out = out.clamp(0.0, 1.0)
        if self.use_fadapter:
            out = self._apply_fadapter(out, x)
        if self.use_dcnres:
            # residual deformable conv on the frozen NORES output; features from
            # the frozen deg_stem only (U is not used)
            y0 = out.float()
            size = self.stem_size
            xs = (x if x.shape[-2:] == (size, size) else
                  F.interpolate(x, size=(size, size), mode="bilinear",
                                align_corners=False))
            fs = self.deg_stem(xs)
            p = self.drn_head(fs).float()
            G = self.grid
            off = self.dcnr_max_off * torch.tanh(F.interpolate(
                p[:, :18].view(b, 18, G, G), size=(h, w), mode="bilinear",
                align_corners=False))
            mask = 2.0 * torch.sigmoid(F.interpolate(
                p[:, 18:27].view(b, 9, G, G), size=(h, w), mode="bilinear",
                align_corners=False))
            yd = deform_conv2d(y0, off, self.dcnr_weight, bias=None,
                               stride=(1, 1), padding=(1, 1),
                               dilation=(1, 1), mask=mask)
            res = self.dcnr_scale * torch.tanh(yd - y0)
            self.last_dcn_res = res
            out = (y0 + res).clamp(0.0, 1.0)
        return out


def phys_recon(j, t, tb, a, x):
    """How well the restored image re-degrades into the observed one."""
    rec = (j * t + (1.0 - tb) * a).clamp(0.0, 1.0)
    return F.l1_loss(rec, x) + 0.1 * v7.gradient_loss(rec, x)


def tv_loss(*maps: torch.Tensor) -> torch.Tensor:
    total = torch.zeros((), device=maps[0].device)
    for m in maps:
        total = total + (m[:, :, 1:, :] - m[:, :, :-1, :]).abs().mean()
        total = total + (m[:, :, :, 1:] - m[:, :, :, :-1]).abs().mean()
    return total


def run_epoch_phys(model, loader, optimizer, device, perceptual=None,
                   perceptual_weight: float = 0.05, use_amp: bool = False,
                   rec_weight: float = 0.5, tv_weight: float = 0.02,
                   log_every: int = 0, tag: str = ""):
    """L1 + gradient + perceptual on J, plus the physical reconstruction term."""
    training = optimizer is not None
    model.train(training)
    total, count = 0.0, 0
    use_amp_cuda = use_amp and training and device.type == "cuda"
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp_cuda)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp_cuda)

    for batch in progress(loader, log_every, tag):
        rgb = batch[0].to(device, non_blocking=True)
        target = batch[1].to(device, non_blocking=True)
        with torch.set_grad_enabled(training):
            with torch.cuda.amp.autocast(enabled=use_amp_cuda):
                j, t, tb, a = model(rgb, return_phys=True)
                j = j.clamp(0.0, 1.0)
                loss = F.l1_loss(j, target) + 0.1 * v7.gradient_loss(j, target)
                if perceptual is not None:
                    loss = loss + perceptual_weight * perceptual(j, target)
                loss = loss + rec_weight * phys_recon(j, t, tb, a, rgb)
                if tv_weight:
                    loss = loss + tv_weight * tv_loss(t, tb)
            if training:
                optimizer.zero_grad(set_to_none=True)
                if use_amp_cuda:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
        total += loss.item() * rgb.size(0)
        count += rgb.size(0)
    return total / max(count, 1)


class WithDomain(Dataset):
    """Adds the source id as a third item so the loader can feed DomainAffine."""
    def __init__(self, ds: Dataset, names):
        self.ds = ds
        srcs = [n.split("__", 1)[0] for n in names]
        self.sources = sorted(set(srcs))
        self.index = {s: i for i, s in enumerate(self.sources)}
        self.doms = [self.index[s] for s in srcs]

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        a, b = self.ds[i]
        return a, b, self.doms[i]


class ReqAffine(nn.Module):
    """Colour affine whose 12 numbers are predicted from the *repair requirement*.

    A30 reads three hand-made statistics and gets +0.20 dB of true adaptivity.
    The architecture note argues those three numbers cannot describe local light,
    regional colour decay or contrast loss, so here the conditioner is the
    seven-dimensional requirement vector z_r (r_R, r_G, r_B, r_L, r_ab,
    r_contrast, r_detail) produced by the paired-difference descriptor.

    Same 12-parameter output space as A30 on purpose: it isolates the value of
    the *information* in z_r from the value of extra capacity. If this cannot
    beat A30, a bigger conditional branch will not either.

    z_r is supervised separately (see train_req_predictor.py) and, in deployment,
    predicted from the input image alone; passing the ground-truth vector here is
    the oracle ceiling of that route.
    """

    def __init__(self, net, dim: int = 7, hidden: int = 32, use_stats: bool = True):
        super().__init__()
        self.net = net
        self.dim = dim
        self.use_stats = use_stats
        cin = dim + (3 if use_stats else 0)
        self.mlp = nn.Sequential(
            nn.Linear(cin, hidden), nn.SiLU(inplace=True),
            nn.Linear(hidden, hidden), nn.SiLU(inplace=True),
            nn.Linear(hidden, 12),
        )
        nn.init.normal_(self.mlp[-1].weight, std=1e-3)
        nn.init.zeros_(self.mlp[-1].bias)
        self.register_buffer("mu", torch.zeros(dim))
        self.register_buffer("sd", torch.ones(dim))
        self.register_buffer("smu", torch.tensor([0.35, 0.10, 0.12]))
        self.register_buffer("ssd", torch.tensor([0.20, 0.05, 0.10]))

    def set_req_stats(self, mu, sd):
        with torch.no_grad():
            self.mu.copy_(torch.as_tensor(mu, dtype=self.mu.dtype))
            self.sd.copy_(torch.as_tensor(sd, dtype=self.sd.dtype).clamp_min(1e-6))

    def _params(self, x, z):
        h = (z - self.mu) / self.sd
        if self.use_stats:
            h = torch.cat([h, (image_stats(x) - self.smu) / self.ssd], dim=1)
        return self.mlp(h)

    def forward(self, x, z):
        p = self._params(x, z)
        si = 1.0 + 0.5 * torch.tanh(p[:, 0:3]).view(-1, 3, 1, 1)
        bi = 0.2 * torch.tanh(p[:, 3:6]).view(-1, 3, 1, 1)
        so = 1.0 + 0.5 * torch.tanh(p[:, 6:9]).view(-1, 3, 1, 1)
        bo = 0.2 * torch.tanh(p[:, 9:12]).view(-1, 3, 1, 1)
        return self.net(x * si + bi) * so + bo

    @torch.no_grad()
    def affine_of(self, x, z):
        p = self._params(x, z)
        return (1.0 + 0.5 * torch.tanh(p[:, 0:3]), 0.2 * torch.tanh(p[:, 3:6]),
                1.0 + 0.5 * torch.tanh(p[:, 6:9]), 0.2 * torch.tanh(p[:, 9:12]))


class WithReq(Dataset):
    """Adds the requirement vector (and optionally its spatial map) to each item.

    With ``with_map`` the dataset must also return its crop window (``box=True``);
    the 4x32x32 requirement map is defined on the whole image, so it is cropped by
    the same relative window and resampled back to 32x32. Without that alignment a
    random crop would pair an image patch with a map of a different location.
    """

    def __init__(self, ds: Dataset, names, npz_path: Path, dim: int = 7,
                 with_map: bool = False):
        self.ds = ds
        d = np.load(npz_path, allow_pickle=True)
        table = {str(n): z for n, z in zip(d["names"], d["z"])}
        self.z = [torch.from_numpy(table[str(n)].astype("float32"))
                  if str(n) in table else torch.zeros(dim) for n in names]
        self.with_map = with_map
        if with_map:
            mtable = {str(n): m for n, m in zip(d["names"], d["maps"])}
            self.m = [torch.from_numpy(mtable[str(n)].astype("float32"))
                      if str(n) in mtable else torch.zeros(4, 32, 32) for n in names]

    def __len__(self):
        return len(self.ds)

    def _crop_map(self, m, box):
        y, x, ch, cw, H, W = box
        g = m.shape[-1]
        r0, r1 = int(y / H * g), max(int(y / H * g) + 1, int(round((y + ch) / H * g)))
        c0, c1 = int(x / W * g), max(int(x / W * g) + 1, int(round((x + cw) / W * g)))
        sub = m[:, r0:r1, c0:c1]
        if sub.shape[-2:] != (g, g):
            sub = F.interpolate(sub.unsqueeze(0), size=(g, g), mode="nearest")[0]
        return sub

    def __getitem__(self, i):
        out = self.ds[i]
        if len(out) == 3:
            a, b, box = out
        else:
            a, b = out
            box = None
        if not self.with_map:
            return a, b, self.z[i]
        m = self.m[i]
        if box is not None:
            m = self._crop_map(m, box)
        return a, b, self.z[i], m



class ReqCNN(nn.Module):
    """Requirement predictor (image-only variant). Same layout as train_req_predictor.Reg
    so a checkpoint from runs/req_img/best.pt loads without translation."""

    def __init__(self, cin=3, cout=7, width=32):
        super().__init__()
        c = width
        self.net = nn.Sequential(
            nn.Conv2d(cin, c, 3, 2, 1), nn.GroupNorm(4, c), nn.SiLU(),
            nn.Conv2d(c, c * 2, 3, 2, 1), nn.GroupNorm(4, c * 2), nn.SiLU(),
            nn.Conv2d(c * 2, c * 3, 3, 2, 1), nn.GroupNorm(6, c * 3), nn.SiLU(),
            nn.Conv2d(c * 3, c * 4, 3, 2, 1), nn.GroupNorm(8, c * 4), nn.SiLU(),
            nn.Conv2d(c * 4, c * 4, 3, 2, 1), nn.GroupNorm(8, c * 4), nn.SiLU())
        self.fc = nn.Sequential(nn.Linear(c * 4, 128), nn.SiLU(), nn.Linear(128, cout))

    def forward(self, x):
        return self.fc(self.net(x).mean((2, 3)))


class LocalHead(nn.Module):
    """Per-pixel residual driven by the spatial requirement map (section 9.2).

    Two levels, half resolution then full: the coarse level decides *where* the
    image is under-corrected, the full-res level turns that into a smooth residual.
    The last convolution is zero-initialised, so adding this branch to a trained
    SDRLite reproduces it exactly at step 0.
    """

    def __init__(self, cond_dim: int, ch: int = 32, mch: int = 4, auto: bool = False):
        super().__init__()
        self.auto = auto
        self.r2 = nn.Sequential(
            nn.Conv2d(3 + mch + cond_dim, ch, 3, 1, 1), nn.GroupNorm(8, ch), nn.SiLU(inplace=True),
            nn.Conv2d(ch, ch, 3, 1, 1), nn.GroupNorm(8, ch), nn.SiLU(inplace=True))
        self.r1 = nn.Sequential(
            nn.Conv2d(ch + 3 + mch, ch, 3, 1, 1), nn.GroupNorm(8, ch), nn.SiLU(inplace=True),
            nn.Conv2d(ch, ch, 3, 1, 1), nn.GroupNorm(8, ch), nn.SiLU(inplace=True),
            nn.Conv2d(ch, 3, 3, 1, 1))
        nn.init.zeros_(self.r1[-1].weight)
        nn.init.zeros_(self.r1[-1].bias)
        if auto:
            # Predicts *where to repair* straight from the input, so the branch no
            # longer depends on the requirement-map predictor. "Which region is dark /
            # hazy / colour-cast" is visible in the input itself; "how much to lift it"
            # is not, and that is exactly the channel that costs 3.97 dB.
            self.map = nn.Sequential(
                nn.Conv2d(3, 16, 3, 1, 1), nn.GroupNorm(4, 16), nn.SiLU(inplace=True),
                nn.Conv2d(16, mch, 3, 1, 1))
            nn.init.zeros_(self.map[-1].weight)
            nn.init.zeros_(self.map[-1].bias)

    def forward(self, x, m, cond):
        """Everything at half resolution; the residual is upsampled at the end.

        A full-resolution 48-channel stack tripled the step time (3.7 s/step at
        batch 32 against 0.8 for the bare trunk) for a correction that is smooth by
        construction. Half resolution costs ~1/4 of the FLOPs and keeps the branch
        local enough to differ from the global low-res one.
        """
        if m is None:
            if not self.auto:
                raise ValueError("LocalHead needs a requirement map (auto=False)")
            x2 = F.interpolate(x, scale_factor=0.5, mode="area")
            m2 = self.map(x2)
        else:
            if m.dim() == 3:
                m = m.unsqueeze(0)
            x2 = F.interpolate(x, scale_factor=0.5, mode="area")
            m2 = F.interpolate(m, size=x2.shape[-2:], mode="nearest")
        c2 = cond[:, :, None, None].expand(-1, -1, x2.shape[-2], x2.shape[-1])
        f = self.r2(torch.cat([x2, m2, c2], dim=1))
        d = self.r1(torch.cat([f, x2, m2], dim=1))
        return F.interpolate(d, size=x.shape[-2:], mode="bilinear", align_corners=False)


class SDRLite(nn.Module):
    """Feature-level conditioning: FiLM inside the V7 decoder + a low-resolution residual.

    The 12-parameter colour affine saturates at ~24.1 dB no matter what conditioning
    vector it is given (A30 24.097 / predicted colour 24.082 / predicted 7-dim 23.985
    against an oracle ceiling of 26.655). The diagnosis is that the *output space*, not
    the information, is the limit: twelve global numbers cannot express local contrast
    or depth-dependent colour decay.

    This module keeps RGBEnhancerV7 as the shared restoration trunk and adds
      (a) FiLM on the two decoder feature maps, gamma/beta predicted from z_r, and
      (b) a low-resolution residual branch that sees a 1/4-scale copy of the input plus
          the same conditioning vector, so global colour/exposure can be corrected
          before the detail trunk writes its 0.2*tanh residual on top.
    Both heads start at exactly zero, so a warm start reproduces the unwrapped V7 and
    the reported numbers stay comparable with L5/A30.
    """

    def __init__(self, net, dim: int = 7, use_stats: bool = True,
                 use_film: bool = True, use_low: bool = True, hidden: int = 64,
                 use_local: bool = False, use_scene: bool = False,
                 use_local_auto: bool = False):
        super().__init__()
        self.net = net
        self.dim = dim
        self.use_stats = use_stats
        self.use_film = use_film
        self.use_low = use_low
        self.use_local = use_local
        self.use_local_auto = use_local_auto
        self.use_scene = use_scene
        self.hidden = hidden
        self.pred = None          # attached by --e2e-req for joint training
        self.last_z_hat = None
        if use_local:
            self.loc = LocalHead(hidden, 32, 4, auto=use_local_auto)
            # section 9.4: the fusion weights are learned, not fixed. They start at 1.0
            # because both branches are zero-initialised, so this is still identity.
            self.alpha_low = nn.Parameter(torch.ones(1))
            self.alpha_loc = nn.Parameter(torch.ones(1))
        c1 = 32 if net.wide else 24
        c2 = 64 if net.wide else 48
        c3 = 128 if net.wide else 96
        cin = dim + (3 if use_stats else 0) + (64 if use_scene else 0)
        self.cond = nn.Sequential(
            nn.Linear(cin, hidden), nn.SiLU(inplace=True),
            nn.Linear(hidden, hidden), nn.SiLU(inplace=True))
        if use_scene:
            # section 4, weak version: a 64-dim continuous scene vector summarising the
            # two coarsest encoder stages. Not a classifier over dataset ids.
            self.scene = nn.Sequential(
                nn.Linear(c2 + c3, 128), nn.SiLU(inplace=True),
                nn.Linear(128, 64), nn.SiLU(inplace=True))
        if use_film:
            self.f2 = nn.Linear(hidden, 2 * c2)
            self.f1 = nn.Linear(hidden, 2 * c1)
            for m in (self.f2, self.f1):
                nn.init.zeros_(m.weight)
                nn.init.zeros_(m.bias)
        if use_low:
            self.low = nn.Sequential(
                nn.Conv2d(3 + hidden, 48, 3, padding=1), nn.GroupNorm(8, 48), nn.SiLU(inplace=True),
                nn.Conv2d(48, 48, 3, padding=1), nn.GroupNorm(8, 48), nn.SiLU(inplace=True),
                nn.Conv2d(48, 3, 3, padding=1))
            nn.init.zeros_(self.low[-1].weight)
            nn.init.zeros_(self.low[-1].bias)
        self.register_buffer("mu", torch.zeros(dim))
        self.register_buffer("sd", torch.ones(dim))
        self.register_buffer("smu", torch.tensor([0.35, 0.10, 0.12]))
        self.register_buffer("ssd", torch.tensor([0.20, 0.05, 0.10]))

    def set_req_stats(self, mu, sd):
        with torch.no_grad():
            self.mu.copy_(torch.as_tensor(mu, dtype=self.mu.dtype))
            self.sd.copy_(torch.as_tensor(sd, dtype=self.sd.dtype).clamp_min(1e-6))

    def forward(self, x, z, m=None):
        if self.use_local and m is None and not self.use_local_auto:
            raise ValueError("SDRLite was built with use_local but no map was passed")
        net = self.net
        x1 = net.enc1(x)
        x2 = net.enc2(x1)
        x3 = net.enc3(x2)
        if net.use_ssm:
            x3 = net.ssm(x3)

        if self.pred is not None:
            z = self.pred(x)
            self.last_z_hat = z
        h = (z - self.mu) / self.sd
        if self.use_stats:
            h = torch.cat([h, (image_stats(x) - self.smu) / self.ssd], dim=1)
        if self.use_scene:
            sv = self.scene(torch.cat([x3.mean((2, 3)), x2.mean((2, 3))], dim=1))
            h = torch.cat([h, sv], dim=1)
        cond = self.cond(h)

        f = F.interpolate(x3, size=x2.shape[-2:], mode="bilinear", align_corners=False)
        f = net.dec2(torch.cat([f, x2], dim=1))
        if self.use_film:
            g, b = self.f2(cond).chunk(2, dim=1)
            f = f * (1 + g[:, :, None, None]) + b[:, :, None, None]
        f = F.interpolate(f, size=x1.shape[-2:], mode="bilinear", align_corners=False)
        f = net.dec1(torch.cat([f, x1], dim=1))
        if self.use_film:
            g, b = self.f1(cond).chunk(2, dim=1)
            f = f * (1 + g[:, :, None, None]) + b[:, :, None, None]
        f = F.interpolate(f, size=x.shape[-2:], mode="bilinear", align_corners=False)
        out = x + 0.2 * torch.tanh(net.out(f))

        if self.use_low:
            small = F.interpolate(x, scale_factor=0.25, mode="area")
            hm = cond[:, :, None, None].expand(-1, -1, small.shape[-2], small.shape[-1])
            d = self.low(torch.cat([small, hm], dim=1))
            d = F.interpolate(d, size=x.shape[-2:], mode="bilinear", align_corners=False)
            if self.use_local:
                out = out + self.alpha_low * 0.2 * torch.tanh(d)
            else:
                out = out + 0.2 * torch.tanh(d)

        if self.use_local:
            out = out + self.alpha_loc * 0.2 * torch.tanh(self.loc(x, m, cond))
        out = out.clamp(0.0, 1.0)
        if self.pred is not None:
            return out, self.last_z_hat
        return out


def req_stats_of(npz_path):
    """Mean/std of z_r on the training split, used to normalise the conditioner."""
    d = np.load(npz_path, allow_pickle=True)
    z = d["z"].astype("float32")
    return z.mean(0), z.std(0) + 1e-6


def _ds_names(ds, depth: int = 0):
    """Recover per-sample file names from arbitrary dataset wrappers."""
    if depth > 5:
        raise SystemExit("cannot recover file names")
    if isinstance(getattr(ds, "names", None), list):
        return ds.names[: len(ds)]
    for attr in ("base", "ds"):
        inner = getattr(ds, attr, None)
        if inner is not None:
            return _ds_names(inner, depth + 1)[: len(ds)]
    raise SystemExit("cannot recover file names")


def run_epoch_film(model, loader, optimizer, device, perceptual=None,
                   perceptual_weight: float = 0.05, use_amp: bool = False,
                   ssim_weight: float = 0.0, color_weight: float = 0.0,
                   color_mode: str = "lab", log_every: int = 0, tag: str = "",
                   preserve_weight: float = 0.0, res_weight: float = 0.0):
    """Same objective as run_epoch_ext, but the model also takes a domain id."""
    training = optimizer is not None
    model.train(training)
    total, count = 0.0, 0
    use_amp_cuda = use_amp and training and device.type == "cuda"
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp_cuda)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp_cuda)

    for batch in progress(loader, log_every, tag):
        rgb = batch[0].to(device, non_blocking=True)
        target = batch[1].to(device, non_blocking=True)
        # auto-film (AdaptiveAffine) reads the image only: its dataset returns a
        # 2-tuple, while domain-film / req variants return 3 or 4. Dispatch on the
        # actual length instead of assuming a domain column is present.
        dom = batch[2].to(device, non_blocking=True) if len(batch) > 2 else None
        mp = batch[3].to(device, non_blocking=True) if len(batch) > 3 else None
        with torch.set_grad_enabled(training):
            with torch.cuda.amp.autocast(enabled=use_amp_cuda):
                if mp is not None:
                    output = model(rgb, dom, mp)
                elif dom is not None:
                    output = model(rgb, dom)
                else:
                    output = model(rgb)
                loss = F.l1_loss(output, target) + 0.1 * v7.gradient_loss(output, target)
                if perceptual is not None:
                    loss = loss + perceptual_weight * perceptual(output, target)
            if ssim_weight:
                loss = loss + ssim_weight * ssim_loss(output.float(), target.float())
            if color_weight:
                loss = loss + color_weight * color_loss(output.float(), target.float(), color_mode)
            if preserve_weight and mp is not None:
                loss = loss + preserve_weight * preserve_loss(
                    output.float(), rgb.float(), mp.float())
            if training and res_weight and getattr(model, "use_dcnres", False):
                res = getattr(model, "last_dcn_res", None)
                if res is not None:
                    loss = loss + res_weight * (res.float() / model.dcnr_scale).pow(2).mean()
            if training:
                optimizer.zero_grad(set_to_none=True)
                if use_amp_cuda:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
        total += loss.item() * rgb.size(0)
        count += rgb.size(0)
    return total / max(count, 1)


# ---------------------------------------------------------------------------
# optional extra losses (stage 2). Kept here, not in train_rgb_v7, so the
# stage-0/1 baseline path stays bit-identical to the original recipe.
# ---------------------------------------------------------------------------

def preserve_loss(pred, inp, m):
    """Section 10: do not rewrite what does not need repair.

    The spatial requirement map says where the target differs from the input. Its
    near-zero entries are the region with nothing to fix, and the residual there is
    penalised. The Gaussian width follows the image's own 90th percentile, so the
    term does not depend on the absolute scale of the map -- which matters because
    the predicted maps are systematically flatter than the true ones (std only
    25-44% of truth).
    """
    n = m.abs().mean(1, keepdim=True)
    n = F.interpolate(n, size=pred.shape[-2:], mode="bilinear", align_corners=False)
    # adaptive width: proportional to the 90th percentile of this image's own need,
    # so a flat (under-scaled) predicted map still yields a usable mask
    tau = 0.25 * n.flatten(1).quantile(0.9, dim=1).view(-1, 1, 1, 1) + 1e-6
    w = torch.exp(-((n / tau) ** 2))
    res = (pred - inp).abs().mean(1, keepdim=True)
    return (res * w).sum() / (w.sum() + 1e-6)


def _gauss_window(ch: int, k: int = 11, sigma: float = 1.5, device=None):
    x = torch.arange(k, dtype=torch.float32, device=device) - (k - 1) / 2
    g = torch.exp(-(x ** 2) / (2 * sigma ** 2))
    g = (g / g.sum())
    w = (g[:, None] * g[None, :])[None, None].repeat(ch, 1, 1, 1)
    return w


def ssim_loss(pred, tgt, k: int = 11, sigma: float = 1.5):
    """1 - mean SSIM, computed per channel on the whole crop."""
    ch = pred.shape[1]
    w = _gauss_window(ch, k, sigma, pred.device).to(pred.dtype)
    pad = k // 2
    mu1 = F.conv2d(pred, w, padding=pad, groups=ch)
    mu2 = F.conv2d(tgt, w, padding=pad, groups=ch)
    s11 = F.conv2d(pred * pred, w, padding=pad, groups=ch) - mu1 ** 2
    s22 = F.conv2d(tgt * tgt, w, padding=pad, groups=ch) - mu2 ** 2
    s12 = F.conv2d(pred * tgt, w, padding=pad, groups=ch) - mu1 * mu2
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    num = (2 * mu1 * mu2 + c1) * (2 * s12 + c2)
    den = (mu1 ** 2 + mu2 ** 2 + c1) * (s11 + s22 + c2)
    return 1.0 - (num / den).mean()


def rgb_to_lab(x):
    """Differentiable sRGB -> CIELAB (D65). Returns L/100, a/128, b/128."""
    c = torch.where(x > 0.04045, ((x + 0.055) / 1.055) ** 2.4, x / 12.92)
    m = torch.tensor([[0.4124564, 0.3575761, 0.1804375],
                      [0.2126729, 0.7151522, 0.0721750],
                      [0.0193339, 0.1191920, 0.9503041]],
                     dtype=x.dtype, device=x.device)
    xyz = torch.einsum("ij,njhw->nihw", m, c)
    white = torch.tensor([0.95047, 1.0, 1.08883], dtype=x.dtype, device=x.device)
    t = xyz / white.view(1, 3, 1, 1)
    d = 6.0 / 29.0
    f = torch.where(t > d ** 3, t.clamp_min(1e-8) ** (1.0 / 3.0),
                    t / (3 * d * d) + 4.0 / 29.0)
    L = 116.0 * f[:, 1] - 16.0
    a = 500.0 * (f[:, 0] - f[:, 1])
    b = 200.0 * (f[:, 1] - f[:, 2])
    return L / 100.0, a / 128.0, b / 128.0


def color_loss(pred, tgt, mode: str = "lab"):
    if mode == "lab":
        p, t = rgb_to_lab(pred), rgb_to_lab(tgt)
        # chroma channels carry the colour-cast error; up-weight them
        return (F.l1_loss(p[0], t[0]) + 2.0 * F.l1_loss(p[1], t[1])
                + 2.0 * F.l1_loss(p[2], t[2]))
    return F.l1_loss(pred, tgt)


def run_epoch_e2e(model, loader, optimizer, device, perceptual=None,
                  perceptual_weight: float = 0.05, e2e_w: float = 0.5,
                  ssim_weight: float = 0.0, log_every: int = 0, tag: str = ""):
    """Reconstruction objective plus the paired-difference supervision on z_r.

    Same loss as run_epoch_film, plus ``e2e_w * L1(z_hat, z_r*)``. The predictor sees
    the same crop the enhancer sees, so no full-image statistics leak in.
    """
    training = optimizer is not None
    model.train(training)
    total, count, rec_total = 0.0, 0, 0.0
    for batch in progress(loader, log_every, tag):
        rgb = batch[0].to(device, non_blocking=True)
        target = batch[1].to(device, non_blocking=True)
        zt = batch[2].to(device, non_blocking=True)
        with torch.set_grad_enabled(training):
            output, z_hat = model(rgb, zt)
            rec = F.l1_loss(output, target) + 0.1 * v7.gradient_loss(output, target)
            if perceptual is not None:
                rec = rec + perceptual_weight * perceptual(output, target)
            if ssim_weight:
                rec = rec + ssim_weight * ssim_loss(output.float(), target.float())
            loss = rec + e2e_w * F.l1_loss(z_hat, zt)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        total += loss.item() * rgb.size(0)
        rec_total += rec.item() * rgb.size(0)
        count += rgb.size(0)
    if log_every:
        print(f"        rec {rec_total/max(count,1):.5f}", flush=True)
    return total / max(count, 1)


def run_epoch_ext(model, loader, optimizer, device, perceptual=None,
                  perceptual_weight: float = 0.05, use_amp: bool = False,
                  ssim_weight: float = 0.0, color_weight: float = 0.0,
                  color_mode: str = "lab", log_every: int = 0, tag: str = ""):
    """v7.run_epoch + optional SSIM / Lab-colour terms."""
    training = optimizer is not None
    model.train(training)
    total, count = 0.0, 0
    use_amp_cuda = use_amp and training and device.type == "cuda"
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp_cuda)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp_cuda)

    for rgb, target in progress(loader, log_every, tag):
        rgb = rgb.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        with torch.set_grad_enabled(training):
            with torch.cuda.amp.autocast(enabled=use_amp_cuda):
                output = model(rgb)
                loss = F.l1_loss(output, target) + 0.1 * v7.gradient_loss(output, target)
                if perceptual is not None:
                    loss = loss + perceptual_weight * perceptual(output, target)
            if ssim_weight:
                loss = loss + ssim_weight * ssim_loss(output.float(), target.float())
            if color_weight:
                # float32: the cube root in CIELAB is unstable in fp16
                loss = loss + color_weight * color_loss(output.float(), target.float(), color_mode)
            if training:
                optimizer.zero_grad(set_to_none=True)
                if use_amp_cuda:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
        total += loss.item() * rgb.size(0)
        count += rgb.size(0)
    return total / max(count, 1)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=ROOT / "enhance_dataset")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--crop-size", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--output", type=Path, default=ROOT / "checkpoints_enh_gpu")
    p.add_argument("--perceptual-weight", type=float, default=0.05)
    p.add_argument("--ssim-weight", type=float, default=0.0,
                   help="stage 2.1: weight of 1-SSIM term (0 = off)")
    p.add_argument("--color-weight", type=float, default=0.0,
                   help="stage 2.2: weight of Lab colour L1 term (0 = off)")
    p.add_argument("--color-mode", default="lab", choices=["lab", "rgb"])
    p.add_argument("--samples-per-epoch", type=int, default=0,
                   help="cap samples/epoch via a seed-fixed stratified random subset "
                        "across all sources (0 = use the full training set)")
    p.add_argument("--limit-val", type=int, default=0, help="smoke only: cap val batches")
    p.add_argument("--phys-head", action="store_true",
                   help="E2: add the physical (transmission) head and the formation-model "
                        "reconstruction loss; output must stay re-degradable to the input")
    p.add_argument("--phys-rec-weight", type=float, default=0.5,
                   help="weight of the reconstruction consistency term I ~ J*t+(1-t_b)*A")
    p.add_argument("--phys-tv-weight", type=float, default=0.02,
                   help="weight of the TV smoothness prior on t and t_b")
    p.add_argument("--phys-ch", type=int, default=24, help="width of the transmission head")
    p.add_argument("--phys-a-learn", action="store_true",
                   help="let the background light A deviate from the fixed analytic line "
                        "(zero-init residual on the input statistics; 21 params)")
    p.add_argument("--phys-perpix", action="store_true",
                   help="perpix-t: drop the per-image scalar logit path (t is a pure "
                        "spatial map with a non-saturated bias + pooled context)")
    p.add_argument("--finessm", action="store_true",
                   help="FineSSM: low-res dual-branch SSM head (degradation feature U + "
                        "per-cell 3x3+bias colour affine, identity at init)")
    p.add_argument("--finessm-ch", type=int, default=48, help="width of FineSSM branches")
    p.add_argument("--finessm-grid", type=int, default=16,
                   help="cell grid G (GxG cells cover the image; 16 -> 16px cells at 256)")
    p.add_argument("--finessm-state", type=int, default=16, help="SSM state dim")
    p.add_argument("--finessm-expand", type=int, default=1, help="SSM inner expansion")
    p.add_argument("--finessm-nores", action="store_true",
                   help="drop the small low-res RGB residual branch (affine only)")
    p.add_argument("--finessm-nou", action="store_true",
                   help="ablation: drop the degradation SSM branch U "
                        "(colour branch reads input/output stems only)")
    p.add_argument("--finessm-diag", action="store_true",
                   help="ablation: diagonal 3-gain+3-bias affine instead of full 3x3+bias")
    p.add_argument("--finessm-dcn", action="store_true",
                   help="replace the per-cell colour affine with a deformable 3x3 conv "
                        "whose offsets/masks are predicted by the low-res SSM head "
                        "(implies no low-res RGB residual)")
    p.add_argument("--finessm-hybrid", action="store_true",
                   help="hybrid: keep the per-cell 3x3+bias colour affine AND the "
                        "deformable 3x3 conv spatial branch, sharing the low-res "
                        "SSM colour feature (identity at init)")
    p.add_argument("--finessm-hybrid-mode", choices=["seq", "dcn_first", "par"],
                   default="seq",
                   help="hybrid order: seq=affine then DCN (default), dcn_first= "
                        "DCN then affine, par=affine(j)+DCN(j)-j")
    p.add_argument("--finessm-freq", action="store_true",
                   help="v2 dir1: add log-magnitude spectrum path (16x16, 1x1 proj) to "
                        "the degradation branch and phase cos/sin aux to colour fusion")
    p.add_argument("--finessm-gate", action="store_true",
                   help="v2 dir2: degradation-guided per-cell gate g from U scales "
                        "raw_M by (0.5+g) before tanh; uniform 1.0 at init")
    p.add_argument("--finessm-fadapter", action="store_true",
                   help="F2 narrow frequency residual adapter on a frozen NORES "
                        "base: global 3x3+bias residual from a 12-d log-magnitude "
                        "descriptor, zero-init; requires --init F_nores/best.pt")
    p.add_argument("--finessm-fadapter-ctrl", action="store_true",
                   help="control for --finessm-fadapter: descriptor is rolled "
                        "across the batch during training and neutral at eval")
    p.add_argument("--finessm-fadapter-spatial", action="store_true",
                   help="F3: frequency-conditioned per-cell (grid x grid) bias "
                        "residual instead of the global 3x3+bias residual; "
                        "requires --finessm-fadapter")
    p.add_argument("--finessm-dcnres", action="store_true",
                   help="P0-B: lightweight deformable-conv residual adapter on a "
                        "frozen NORES base (offsets +-2 px, per-tap mask, residual "
                        "<=0.1*tanh, deg_stem features only, U not used); requires "
                        "--init runs/F_nores/best.pt")
    p.add_argument("--finessm-dcnres-l2", type=float, default=0.02,
                   help="weight of the normalised residual L2 penalty "
                        "(mean((res/0.1)^2)) for --finessm-dcnres")
    p.add_argument("--fadapter-batches", type=int, default=24,
                   help="number of train batches used to estimate the fixed 12-d "
                        "descriptor mean/std of the frequency adapter")
    p.add_argument("--phys-synth-aug", type=float, default=0.0,
                   help="P1: fraction of training pairs whose input is replaced by a "
                        "physically re-degraded version of the clean target "
                        "(I = t*J + (1-t_b)*A); 0 disables")
    p.add_argument("--phys-synth-ctrl", action="store_true",
                   help="control for --phys-synth-aug: fixed A/beta and a fixed "
                        "vertical depth ramp instead of per-image physical sampling")
    p.add_argument("--phys-tmin", type=float, default=0.1,
                   help="lower bound of t (1/t = at most this much gain)")
    p.add_argument("--max-steps", type=int, default=0, help="benchmark/smoke only")
    p.add_argument("--log-every", type=int, default=50, help="print every N batches (0=off)")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--init", type=Path, default=None,
                   help="warm start: load model weights from this checkpoint")
    p.add_argument("--only-source", type=str, default="",
                   help="train/val on one source prefix only (e.g. 'uieb'); used for the "
                        "single-domain vs mixed control experiment")
    p.add_argument("--source-weight", type=str, default="",
                   help="oversample by source prefix, e.g. 'video=3,uieb=2' "
                        "(WeightedRandomSampler, files are not duplicated)")
    p.add_argument("--domain-film", action="store_true",
                   help="stage 3: per-domain input/output affine (12 params "
                        "per source) so each domain can colour-correct its own way")
    p.add_argument("--auto-film", action="store_true",
                   help="deployable variant: predict the same 12 affine numbers from "
                        "three statistics of the input image, so no domain label is "
                        "needed at test time (mutually exclusive with --domain-film)")
    p.add_argument("--auto-film-fixed", action="store_true",
                   help="with --auto-film: pin the statistics to constants, i.e. train "
                        "a pure 12-parameter global colour transform from scratch. "
                        "Ablation for how much the adaptive part is worth.")
    p.add_argument("--req-film", action="store_true",
                   help="condition the colour affine on the 7-dim repair requirement z_r "
                        "(architecture note B4/B6); needs --req-train-npz/--req-val-npz")
    p.add_argument("--req-train-npz", type=Path, default=None)
    p.add_argument("--req-val-npz", type=Path, default=None)
    p.add_argument("--sdr", action="store_true",
                   help="feature-level conditioning: FiLM in the V7 decoder + low-res residual "
                        "(requires --req-*-npz; ignores the 12-parameter affine)")
    p.add_argument("--sdr-nofilm", action="store_true", help="with --sdr: disable FiLM")
    p.add_argument("--sdr-local", action="store_true",
                   help="with --sdr: add the local residual branch driven by the 4x32x32 "
                        "spatial requirement map (section 9.2) and learnable fusion weights")
    p.add_argument("--sdr-local-auto", action="store_true",
                   help="with --sdr-local: the branch predicts the repair-strength map from "
                        "the input itself instead of consuming the requirement map, so no "
                        "requirement predictor is needed at test time (no maps in the npz)")
    p.add_argument("--scene", action="store_true",
                   help="with --sdr: add a 64-dim continuous scene vector taken from the "
                        "two coarsest encoder stages as extra conditioning (section 4)")
    p.add_argument("--e2e-req", type=Path, default=None,
                   help="jointly train this requirement predictor (a Reg CNN checkpoint) with "
                        "the enhancement net: z_hat = pred(crop), L = rec + w*L1(z_hat, z_true) "
                        "(section 12, ablation B6)")
    p.add_argument("--e2e-w", type=float, default=0.5)
    p.add_argument("--e2e-lr", type=float, default=5e-5,
                   help="learning rate for the predictor inside the joint objective")
    p.add_argument("--req-dim", type=int, default=7,
                   help="dimension of the requirement vector in --req-*-npz (3 for colour only)")
    p.add_argument("--sdr-nolow", action="store_true", help="with --sdr: disable the low-res branch")
    p.add_argument("--freeze-trunk-epochs", type=int, default=0,
                   help="section 11 two-stage schedule: keep the V7 trunk frozen for this many "
                        "epochs and train only the conditioning branch, then unfreeze")
    p.add_argument("--lr-frozen", type=float, default=1e-3,
                   help="learning rate used while the trunk is frozen")
    p.add_argument("--preserve-weight", type=float, default=0.0,
                   help="section 10 fidelity term: penalty on the residual where the spatial "
                        "requirement map says nothing needs repair (needs --sdr-local)")
    p.add_argument("--req-nostats", action="store_true",
                   help="with --req-film: condition on z_r only, drop the image statistics")
    p.add_argument("--amp", action="store_true", help="fp16 autocast (off by default)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--wide", action="store_true")
    p.add_argument("--deep", action="store_true")
    p.add_argument("--perceptual", action="store_true")
    p.add_argument("--fdfef", action="store_true")
    p.add_argument("--ssm", action="store_true")
    p.add_argument("--ssm-d-state", type=int, default=16)
    p.add_argument("--ssm-expand", type=int, default=2)
    p.add_argument("--ssm-unidirectional", action="store_true")
    args = p.parse_args()
    if args.sdr_local_auto and not args.sdr_local:
        raise SystemExit("--sdr-local-auto needs --sdr-local")
    if args.phys_head and (args.domain_film or args.auto_film or args.req_film):
        raise SystemExit("--phys-head is not wired together with the film wrappers yet; "
                         "run it on the bare backbone first")
    if args.finessm and (args.phys_head or args.domain_film or args.auto_film
                         or args.req_film):
        raise SystemExit("--finessm is mutually exclusive with --phys-head and the "
                         "film wrappers")
    if args.finessm_fadapter_ctrl and not args.finessm_fadapter:
        raise SystemExit("--finessm-fadapter-ctrl needs --finessm-fadapter")
    if args.finessm_fadapter and not args.finessm:
        raise SystemExit("--finessm-fadapter needs --finessm")
    if args.finessm_fadapter_spatial and not args.finessm_fadapter:
        raise SystemExit("--finessm-fadapter-spatial needs --finessm-fadapter")
    if args.finessm_hybrid and args.finessm_dcn:
        raise SystemExit("--finessm-hybrid already contains the DCN branch; "
                         "do not pass --finessm-dcn")
    if args.finessm_dcnres and not args.finessm:
        raise SystemExit("--finessm-dcnres needs --finessm")
    if not (0.0 <= args.phys_synth_aug < 1.0):
        raise SystemExit("--phys-synth-aug must be in [0, 1)")
    if args.phys_synth_ctrl and args.phys_synth_aug <= 0:
        raise SystemExit("--phys-synth-ctrl needs --phys-synth-aug > 0")

    v7.set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
        print(f"[gpu] {torch.cuda.get_device_name(0)} "
              f"{torch.cuda.get_device_properties(0).total_memory/2**30:.1f} GB | "
              f"torch {torch.__version__} amp={args.amp}")
    else:
        print("[warn] no cuda visible, falling back to cpu")

    only = args.only_source.strip() or None
    train_ds = EnhancePairs(args.data, "train", crop=args.crop_size, augment=True,
                            box=args.req_film and args.sdr_local, source=only)
    val_ds = EvalPairs(args.data, "val", size=args.crop_size, source=only)
    print(f"[data] train pairs={len(train_ds)} val pairs={len(val_ds)}"
          + (f" (source={only})" if only else ""))
    if args.samples_per_epoch:
        train_ds = StratifiedSubset(train_ds, args.samples_per_epoch, seed=args.seed)
        cnt = Counter(n.split("__", 1)[0] for n in train_ds.names)
        print(f"[data] stratified subsample train to {len(train_ds)} per epoch: "
              + "  ".join(f"{k}:{cnt[k]}" for k in sorted(cnt)), flush=True)
    if args.limit_val:
        val_ds = Limit(val_ds, args.limit_val)

    pin = device.type == "cuda"
    # ---- weighted sampling (exp 1.1 / 1.2) ----
    sampler = None
    if args.source_weight:
        if args.samples_per_epoch:
            raise SystemExit("--source-weight cannot be combined with --samples-per-epoch")
        wmap = {}
        for item in args.source_weight.split(","):
            k, v = item.split("=")
            wmap[k.strip()] = float(v)
        srcs = [n.split("__", 1)[0] for n in train_ds.names]
        counts = Counter(srcs)
        w = torch.tensor([wmap.get(s, 1.0) for s in srcs], dtype=torch.double)
        sampler = WeightedRandomSampler(w, num_samples=len(w), replacement=True)
        eff = {s: counts[s] * wmap.get(s, 1.0) for s in counts}
        tot = sum(eff.values())
        print("[sample] counts   " + "  ".join(f"{s}:{counts[s]}" for s in sorted(counts)))
        print("[sample] weights  " + "  ".join(f"{s}:x{wmap.get(s, 1.0):g}"
                                               for s in sorted(counts)))
        print("[sample] effective " + "  ".join(f"{s}:{eff[s]/tot*100:.1f}%"
                                                for s in sorted(eff)))

    # ---- domain conditioning (stage 3) ----
    film = args.domain_film
    auto = args.auto_film
    if sum(map(bool, (film, auto, args.req_film))) > 1:
        raise SystemExit("--domain-film / --auto-film / --req-film are mutually exclusive")
    n_dom = 0
    if film:
        train_ds = WithDomain(train_ds, _ds_names(train_ds))
        val_ds = WithDomain(val_ds, _ds_names(val_ds))
        n_dom = len(train_ds.sources)
        print(f"[film] per-domain affine: {n_dom} domains {train_ds.sources}")

    req = args.req_film
    if req:
        if args.req_train_npz is None or args.req_val_npz is None:
            raise SystemExit("--req-film needs --req-train-npz and --req-val-npz")
        want_map = args.sdr_local and not args.sdr_local_auto
        train_ds = WithReq(train_ds, _ds_names(train_ds), args.req_train_npz,
                           dim=args.req_dim, with_map=want_map)
        val_ds = WithReq(val_ds, _ds_names(val_ds), args.req_val_npz,
                         dim=args.req_dim, with_map=want_map)
        print(f"[req] conditioning on 7-dim repair requirement "
              f"(stats={'off' if args.req_nostats else 'on'})")

    if args.phys_synth_aug > 0:
        if film or req:
            raise SystemExit("--phys-synth-aug is not wired with the film/req "
                             "conditional wrappers")
        train_ds = PhysSynthPairs(
            train_ds, frac=args.phys_synth_aug,
            mode="ctrl" if args.phys_synth_ctrl else "phys", seed=args.seed)
        print(f"[phys-synth] {args.phys_synth_aug*100:.0f}% of training pairs get a "
              f"physically re-degraded input from the clean target "
              f"(mode={'fixed-param control' if args.phys_synth_ctrl else 'per-image random A/beta/depth'})",
              flush=True)

    # spawn (not fork): forked workers inherit the parent's CUDA context, which
    # makes the driver account the parent's VRAM twice and OOMs mid-epoch.
    mp_ctx = "spawn" if args.workers > 0 else None
    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=sampler is None, sampler=sampler,
                              num_workers=args.workers, drop_last=True,
                              pin_memory=pin, multiprocessing_context=mp_ctx,
                              persistent_workers=args.workers > 0,
                              prefetch_factor=4 if args.workers > 0 else None)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=max(1, args.workers // 2), drop_last=False,
                            pin_memory=pin, multiprocessing_context=mp_ctx,
                            persistent_workers=args.workers > 0)

    model = v7.RGBEnhancerV7(
        wide=args.wide, deep=args.deep, use_fdfef=args.fdfef,
        use_ssm=args.ssm, ssm_d_state=args.ssm_d_state,
        ssm_expand=args.ssm_expand,
        ssm_bidirectional=not args.ssm_unidirectional,
    ).to(device)
    if film:
        model = DomainAffine(model, n_dom).to(device)
    elif req and args.sdr:
        model = SDRLite(model, dim=args.req_dim, use_stats=not args.req_nostats,
                        use_film=not args.sdr_nofilm,
                        use_low=not args.sdr_nolow,
                        use_local=args.sdr_local,
                        use_local_auto=args.sdr_local_auto,
                        use_scene=args.scene).to(device)
        mu, sd = req_stats_of(args.req_train_npz)
        model.set_req_stats(mu, sd)
        print(f"[sdr] FiLM={not args.sdr_nofilm} low={not args.sdr_nolow} "
              f"local={args.sdr_local} local_auto={args.sdr_local_auto} "
              f"scene={args.scene} dim={args.req_dim} "
              f"stats={not args.req_nostats}")
    elif req:
        model = ReqAffine(model, dim=7, use_stats=not args.req_nostats).to(device)
        mu, sd = req_stats_of(args.req_train_npz)
        model.set_req_stats(mu, sd)
        print("[req] z normalisation mu=" + " ".join(f"{v:+.3f}" for v in mu)
              + "  sd=" + " ".join(f"{v:.3f}" for v in sd))
    elif auto:
        model = AdaptiveAffine(model).to(device)
        if args.auto_film_fixed:
            # Ablation: kill the conditioning. The MLP keeps its parameters and
            # compute, but always sees the same three numbers, so the whole head
            # collapses into one 12-number global colour transform.
            _fx = torch.tensor([0.42, 0.11, 0.16], device=device)

            def _const_stats(x, _f=_fx):
                return _f.unsqueeze(0).expand(x.shape[0], -1).to(dtype=x.dtype)

            globals()["image_stats"] = _const_stats
            print("[film] statistics pinned to constants -> pure global affine")
    if args.phys_head:
        model = PhysLite(model, ch=args.phys_ch, t_lo=args.phys_tmin,
                         a_learn=args.phys_a_learn,
                         perpix=args.phys_perpix).to(device)
        print(f"[phys] transmission head ch={args.phys_ch} t in "
              f"[{args.phys_tmin:g}, 1]; rec weight {args.phys_rec_weight:g}, "
              f"tv {args.phys_tv_weight:g}; A from input statistics "
              f"({'learned residual' if args.phys_a_learn else 'fixed, A_R=0'}); "
              f"t={'perpix (no per-image logit)' if args.phys_perpix else 'global+residual'}")
    if args.finessm:
        model = FineSSMLite(model, ch=args.finessm_ch, grid=args.finessm_grid,
                            d_state=args.finessm_state, expand=args.finessm_expand,
                            use_res=not args.finessm_nores,
                            use_deg=not args.finessm_nou,
                            use_full=not args.finessm_diag,
                            use_dcn=args.finessm_dcn,
                            use_freq=args.finessm_freq,
                            use_gate=args.finessm_gate,
                            use_fadapter=args.finessm_fadapter,
                            fadapter_ctrl=args.finessm_fadapter_ctrl,
                            fadapter_spatial=args.finessm_fadapter_spatial,
                            use_hybrid=args.finessm_hybrid,
                            hybrid_mode=args.finessm_hybrid_mode,
                            use_dcnres=args.finessm_dcnres).to(device)
        n_head = sum(q.numel() for q in model.parameters()) - sum(
            q.numel() for q in model.net.parameters())
        print(f"[finessm] dual-branch low-res SSM head ch={args.finessm_ch} "
              f"grid={args.finessm_grid}x{args.finessm_grid} "
              f"state={args.finessm_state} expand={args.finessm_expand} "
              f"residual={'on' if (not args.finessm_nores and not args.finessm_dcn and not args.finessm_fadapter and not args.finessm_hybrid and not args.finessm_dcnres) else 'off'} "
              f"deg={'on' if not args.finessm_nou else 'off'} "
              f"colour_op={'deformable_conv3x3' if args.finessm_dcn else ('hybrid(3x3+dcn,%s)' % args.finessm_hybrid_mode if args.finessm_hybrid else ('full3x3' if not args.finessm_diag else 'diag'))} "
              f"freq={'on' if args.finessm_freq else 'off'} "
              f"gate={'on' if args.finessm_gate else 'off'} "
              f"fadapter={'ctrl' if args.finessm_fadapter_ctrl else 'on' if args.finessm_fadapter else 'off'} "
              f"{'(spatial bias %dx%d)' % (args.finessm_grid, args.finessm_grid) if args.finessm_fadapter_spatial else '(global affine)'} "
              f"dcnres={'on' if args.finessm_dcnres else 'off'} "
              f"({n_head/1e3:.1f}K head params, identity at init)")
    wrapped = film or auto or req or args.phys_head or args.finessm
    n_params = sum(q.numel() for q in model.parameters())
    e2e = bool(args.e2e_req)
    if e2e:
        ck_p = torch.load(args.e2e_req, map_location="cpu", weights_only=False)
        pred = ReqCNN(3, args.req_dim).to(device)
        pred.load_state_dict(ck_p["model"], strict=True)
        model.pred = pred
        for q in pred.parameters():
            q.requires_grad = True
        print(f"[e2e] joint training with predictor {args.e2e_req} "
              f"(w={args.e2e_w}, pred lr={args.e2e_lr:g})")

    n_base = sum(q.numel() for q in (model.net if wrapped else model).parameters())
    tag_extra = ("domain film" if film else "auto film" if auto else
                 "FineSSM head" if args.finessm else
                 "phys head" if args.phys_head else "")
    print(f"[model] RGBEnhancerV7 params={n_base/1e6:.2f} M"
          + (f" (+{(n_params-n_base)/1e3:.1f}K {tag_extra})" if wrapped else ""))

    if args.init:
        ck_i = torch.load(args.init, map_location="cpu", weights_only=False)
        st = ck_i["model"] if isinstance(ck_i, dict) and "model" in ck_i else ck_i
        if wrapped:
            plain = {k: v for k, v in st.items() if not k.startswith("film.")}
            if any(k.startswith("net.") for k in st):
                missing, unexpected = model.load_state_dict(plain, strict=False)
                print(f"[init] partial restore: {len(missing)} missing, "
                      f"{len(unexpected)} unexpected keys")
            else:
                model.net.load_state_dict(plain, strict=True)
        else:
            model.load_state_dict(st, strict=True)
        ep = ck_i.get("epoch") if isinstance(ck_i, dict) else None
        vl = ck_i.get("val_loss") if isinstance(ck_i, dict) else None
        print(f"[init] warm start from {args.init} "
              f"(epoch {ep}, val {vl if vl is None else round(vl, 5)})")

    perceptual = None
    if args.perceptual:
        perceptual = v7.PerceptualLoss(device).to(device)
        print("[loss] perceptual VGG16 enabled")

    if args.finessm_fadapter or args.finessm_dcnres:
        has_resume = args.resume and (args.output / "last.pt").exists()
        if args.init is None and not has_resume:
            raise SystemExit("--finessm-fadapter/--finessm-dcnres needs --init pointing "
                             "at the frozen NORES checkpoint (e.g. runs/F_nores/best.pt)")
        if args.freeze_trunk_epochs:
            raise SystemExit("--finessm-fadapter/--finessm-dcnres already freezes the "
                             "base model; do not pass --freeze-trunk-epochs")
        for p_ in model.parameters():
            p_.requires_grad = False
        if args.finessm_fadapter:
            for p_ in model.fadapter_parameters():
                p_.requires_grad = True
            print(f"[fadapter] base frozen; trainable adapter params="
                  f"{sum(p.numel() for p in model.fadapter_parameters())}"
                  + (" (CTRL descriptor)" if args.finessm_fadapter_ctrl else ""))
        if args.finessm_dcnres:
            for p_ in model.dcnres_parameters():
                p_.requires_grad = True
            print(f"[dcnres] base frozen; trainable dcn-residual params="
                  f"{sum(p.numel() for p in model.dcnres_parameters())} "
                  f"(offsets +-{model.dcnr_max_off:g}px, residual scale "
                  f"{model.dcnr_scale:g}, L2 weight {args.finessm_dcnres_l2:g})")
        if args.finessm_fadapter and not has_resume:
            model.fit_fadapter_stats(train_loader, device, args.fadapter_batches)

    frozen_ep = args.freeze_trunk_epochs
    if frozen_ep:
        for p_ in model.net.parameters():
            p_.requires_grad = False
        print(f"[stage] trunk frozen for the first {frozen_ep} epoch(s); "
              f"conditioning branch at lr {args.lr_frozen:g}")
    trainable = [p_ for p_ in model.parameters() if p_.requires_grad]
    if e2e:
        core = [p_ for p_ in trainable if p_ not in set(pred.parameters())]
        optimizer = torch.optim.AdamW([
            {"params": core, "lr": args.lr},
            {"params": list(pred.parameters()), "lr": args.e2e_lr}], weight_decay=1e-4)
    else:
        optimizer = torch.optim.AdamW(trainable, lr=args.lr_frozen if frozen_ep else args.lr,
                                      weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5, min_lr=1e-6)

    args.output.mkdir(parents=True, exist_ok=True)
    start_epoch, best_val = 1, float("inf")
    if args.resume and (args.output / "last.pt").exists():
        ck = torch.load(args.output / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        start_epoch = ck["epoch"] + 1
        best_val = ck.get("val_loss", float("inf"))
        print(f"[resume] from epoch {ck['epoch']} (val {best_val:.5f})")

    cfg = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    cfg.update(n_params=n_params,
               device=str(device),
               gpu=torch.cuda.get_device_name(0) if pin else "cpu",
               arch="RGBEnhancerV7/train_rgb_v7.py")
    (args.output / "run_config.json").write_text(
        json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")

    t_start = time.time()
    for epoch in range(start_epoch, args.epochs + 1):
        if frozen_ep and epoch == frozen_ep + 1:
            for p_ in model.net.parameters():
                p_.requires_grad = True
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", factor=0.5, patience=5, min_lr=1e-6)
            print(f"[stage] epoch {epoch}: trunk unfrozen, full model at lr {args.lr:g}")
        t0 = time.time()

        if args.max_steps:  # benchmark mode
            model.train()
            it = iter(train_loader)
            if device.type == "cuda":
                torch.cuda.synchronize()
            for step in range(args.max_steps):
                batch = next(it)
                if wrapped:
                    rgb, tgt = batch[0], batch[1]
                    dom = batch[2].to(device) if len(batch) > 2 else None
                    mp = batch[3].to(device) if len(batch) > 3 else None
                else:
                    rgb, tgt = batch
                rgb, tgt = rgb.to(device), tgt.to(device)
                ctx = torch.cuda.amp.autocast(enabled=args.amp)
                with ctx:
                    if wrapped:
                        if mp is not None:
                            out = model(rgb, dom, mp)
                        elif dom is not None:
                            out = model(rgb, dom)
                        else:
                            out = model(rgb)
                    else:
                        out = model(rgb)
                    if isinstance(out, tuple):
                        out = out[0]
                    loss = (torch.nn.functional.l1_loss(out, tgt)
                            + 0.1 * v7.gradient_loss(out, tgt))
                    if perceptual is not None:
                        loss = loss + args.perceptual_weight * perceptual(out, tgt)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                if step == 0:
                    print(f"[bench] first step ok, loss={loss.item():.4f} "
                          f"peak={torch.cuda.max_memory_allocated()/2**30:.1f}GB"
                          if device.type == "cuda" else
                          f"[bench] first step ok, loss={loss.item():.4f}", flush=True)
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = time.time() - t0
            steps_per_ep = len(train_ds) / args.batch_size
            print(f"[bench] {args.max_steps} steps in {dt:.1f}s "
                  f"-> {dt/args.max_steps:.3f} s/step, "
                  f"{dt/args.max_steps*steps_per_ep/60:.2f} min/epoch @ {len(train_ds)}")
            return

        extra = args.ssim_weight or args.color_weight
        if e2e:
            train_loss = run_epoch_e2e(
                model, train_loader, optimizer, device,
                perceptual=perceptual, perceptual_weight=args.perceptual_weight,
                e2e_w=args.e2e_w, ssim_weight=args.ssim_weight,
                log_every=args.log_every, tag=f"[ep{epoch}] train ")
        elif args.phys_head:
            train_loss = run_epoch_phys(
                model, train_loader, optimizer, device,
                perceptual=perceptual, perceptual_weight=args.perceptual_weight,
                use_amp=args.amp, rec_weight=args.phys_rec_weight,
                tv_weight=args.phys_tv_weight,
                log_every=args.log_every, tag=f"[ep{epoch}] train ")
        elif wrapped:
            train_loss = run_epoch_film(
                model, train_loader, optimizer, device,
                perceptual=perceptual, perceptual_weight=args.perceptual_weight,
                use_amp=args.amp, ssim_weight=args.ssim_weight,
                color_weight=args.color_weight, color_mode=args.color_mode,
                preserve_weight=args.preserve_weight,
                res_weight=args.finessm_dcnres_l2,
                log_every=args.log_every, tag=f"[ep{epoch}] train ")
        elif extra:
            train_loss = run_epoch_ext(
                model, train_loader, optimizer, device,
                perceptual=perceptual, perceptual_weight=args.perceptual_weight,
                use_amp=args.amp, ssim_weight=args.ssim_weight,
                color_weight=args.color_weight, color_mode=args.color_mode,
                log_every=args.log_every, tag=f"[ep{epoch}] train ")
        else:
            train_loss = v7.run_epoch(model, progress(train_loader, args.log_every,
                                                     f"[ep{epoch}] train "),
                                      optimizer, device,
                                      perceptual=perceptual,
                                      perceptual_weight=args.perceptual_weight,
                                      use_amp=args.amp)
        if e2e:
            val_loss = run_epoch_e2e(model, val_loader, None, device,
                                     perceptual=None, e2e_w=args.e2e_w)
        elif args.phys_head:
            val_loss = run_epoch_phys(model, val_loader, None, device,
                                      perceptual=None, rec_weight=args.phys_rec_weight,
                                      tv_weight=args.phys_tv_weight)
        elif wrapped:
            val_loss = run_epoch_film(model, val_loader, None, device,
                                      perceptual=None, use_amp=False)
        else:
            val_loss = v7.run_epoch(model, progress(val_loader, 0), None, device,
                                    perceptual=None)

        lr_now = optimizer.param_groups[0]["lr"]
        dt = time.time() - t0
        eta = dt * (args.epochs - epoch) / 60
        print(f"Epoch {epoch:03d}/{args.epochs} train={train_loss:.5f} "
              f"val={val_loss:.5f} lr={lr_now:.2e} {dt/60:.1f}min ETA {eta:.0f}min",
              flush=True)

        sd = model.state_dict()
        if e2e:
            sd = {k: v for k, v in sd.items() if not k.startswith("pred.")}
        state = {
            "epoch": epoch,
            "model": sd,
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
        if film:
            state["film"] = True
            state["film_mode"] = "domain"
            state["n_dom"] = n_dom
            state["domains"] = list(train_ds.sources)
        elif req and args.sdr:
            state["film"] = True
            state["film_mode"] = "sdr"
            state["sdr_film"] = not args.sdr_nofilm
            state["sdr_low"] = not args.sdr_nolow
            state["sdr_local"] = args.sdr_local
            state["sdr_local_auto"] = args.sdr_local_auto
            state["sdr_scene"] = args.scene
            state["req_dim"] = args.req_dim
            if args.sdr_local:
                state["alpha_low"] = float(model.alpha_low)
                state["alpha_loc"] = float(model.alpha_loc)
            state["req_use_stats"] = not args.req_nostats
            state["req_mu"] = [float(v) for v in model.mu]
            state["req_sd"] = [float(v) for v in model.sd]
        elif req:
            state["film"] = True
            state["film_mode"] = "req"
            state["req_dim"] = 7
            state["req_use_stats"] = not args.req_nostats
            state["req_mu"] = [float(v) for v in model.mu]
            state["req_sd"] = [float(v) for v in model.sd]
        elif auto:
            state["film"] = True
            state["film_mode"] = "fixed" if args.auto_film_fixed else "adaptive"
        elif args.finessm:
            state["film"] = True
            state["film_mode"] = "finessm"
            state["finessm_ch"] = args.finessm_ch
            state["finessm_grid"] = args.finessm_grid
            state["finessm_d_state"] = args.finessm_state
            state["finessm_expand"] = args.finessm_expand
            state["finessm_res"] = not (args.finessm_nores or args.finessm_dcn
                                        or args.finessm_hybrid or args.finessm_dcnres)
            state["finessm_deg"] = not args.finessm_nou
            state["finessm_full"] = not args.finessm_diag
            state["finessm_dcn"] = bool(args.finessm_dcn)
            state["finessm_hybrid"] = bool(args.finessm_hybrid)
            state["finessm_hybrid_mode"] = str(args.finessm_hybrid_mode)
            state["finessm_dcnres"] = bool(args.finessm_dcnres)
            state["finessm_freq"] = bool(args.finessm_freq)
            state["finessm_gate"] = bool(args.finessm_gate)
            state["finessm_fadapter"] = bool(args.finessm_fadapter)
            state["finessm_fadapter_ctrl"] = bool(args.finessm_fadapter_ctrl)
            state["finessm_fadapter_spatial"] = bool(args.finessm_fadapter_spatial)
        elif args.phys_head:
            state["film"] = True
            state["film_mode"] = "phys"
            state["phys_ch"] = args.phys_ch
            state["phys_tmin"] = args.phys_tmin
            state["phys_rec_weight"] = args.phys_rec_weight
            state["phys_tv_weight"] = args.phys_tv_weight
            state["phys_a_learn"] = bool(args.phys_a_learn)
            state["phys_perpix"] = bool(args.phys_perpix)
        torch.save(state, args.output / "last.pt")
        if val_loss < best_val:
            best_val = val_loss
            torch.save(state, args.output / "best.pt")
            print(f"        new best -> {args.output/'best.pt'}", flush=True)
        scheduler.step(val_loss)

    print(f"\nDone in {(time.time()-t_start)/60:.1f} min. best val={best_val:.5f}")


if __name__ == "__main__":
    main()
