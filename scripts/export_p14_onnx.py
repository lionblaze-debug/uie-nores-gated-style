#!/usr/bin/env python3
"""Export the final P14 model (NORES backbone + hflip TTA + gated 5-head style
ensemble) to a single ONNX graph (opset 20).

Input : images float32 [B, 3, H, W] in [0, 1], H and W multiples of 8
        (the evaluation protocol pads with edge mode to /8 and crops back).
Output: enhanced images float32 [B, 3, H, W], clamped to [0, 1].

Implementation notes
--------------------
* The PyTorch checkpoint uses complex FFT ops in every FDFEF block and a
  Python loop over the SSM scan length.  Neither exports cleanly/compactly
  with legacy ONNX tracing, so during export:
    - FDFEF.forward is replaced by a real-valued equivalent using two custom
      ops ``p14onnx::rfft2_ortho`` / ``p14onnx::irfft2_ortho`` which lower to
      ONNX ``DFT`` nodes (opset 20);
    - SimpleSSM.forward is replaced by a vectorised Hillis-Steele prefix scan
      (17 doubling steps, covers up to 131072 tokens = 4K input), using only
      dynamic-shape-friendly tensor ops.
  Both replacements are numerically equivalent (max abs diff < 1e-5 on test
  tensors) and the unpatched training/eval code is untouched.
* Opset 20 is required for the ONNX DFT operator; onnxruntime >= 1.19.
"""
from __future__ import annotations

import argparse
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (HERE, ROOT.parent / "data" / "video131", ROOT.parent / "scripts"):
    if str(_p) not in sys.path and Path(_p).exists():
        sys.path.insert(0, str(_p))

import xbench  # noqa: E402
from train_rgb_v7 import FDFEF, SimpleSSM  # noqa: E402


# ---------------------------------------------------------------------------
# custom FFT ops (PyTorch eager reference + ONNX symbolic -> ONNX DFT)
# ---------------------------------------------------------------------------
@torch.library.custom_op("p14onnx::rfft2_ortho", mutates_args=())
def rfft2_ortho(x: Tensor) -> Tensor:
    return torch.view_as_real(torch.fft.rfft2(x.float(), norm="ortho"))


@rfft2_ortho.register_fake
def _(x: Tensor) -> Tensor:
    B, C, H, W = x.shape
    return x.new_empty((B, C, H, W // 2 + 1, 2))


@torch.library.custom_op("p14onnx::irfft2_ortho", mutates_args=())
def irfft2_ortho(ri: Tensor) -> Tensor:
    H = ri.shape[-3]
    Fq = ri.shape[-2]
    W = 2 * (Fq - 1)
    c = torch.view_as_complex(ri.float().contiguous())
    return torch.fft.irfft2(c, s=(H, W), norm="ortho").float()


@irfft2_ortho.register_fake
def _(ri: Tensor) -> Tensor:
    B, C, H, Fq, _ = ri.shape
    return ri.new_empty((B, C, H, 2 * (Fq - 1)))


def _c_int(g, val):
    return g.op("Constant", value_t=torch.tensor(int(val), dtype=torch.int64))


def _c_int_list(g, vals):
    return g.op("Constant", value_t=torch.tensor([int(v) for v in vals], dtype=torch.int64))


def _c_float(g, val):
    return g.op("Constant", value_t=torch.tensor(float(val), dtype=torch.float32))


def _c_float_list(g, vals):
    return g.op("Constant", value_t=torch.tensor([float(v) for v in vals], dtype=torch.float32))


def sym_rfft2_ortho(g, x):
    shp = g.op("Shape", x)
    H = g.op("Gather", shp, _c_int(g, 2), axis_i=0)
    W = g.op("Gather", shp, _c_int(g, 3), axis_i=0)
    x1 = g.op("Unsqueeze", x, _c_int_list(g, [-1]))
    spec1 = g.op("DFT", x1, W, _c_int(g, 3), onesided_i=1)
    spec2 = g.op("DFT", spec1, H, _c_int(g, 2), onesided_i=0)
    Hf = g.op("Cast", H, to_i=1)
    Wf = g.op("Cast", W, to_i=1)
    hw = g.op("Mul", Hf, Wf)
    sc = g.op("Sqrt", hw)
    inv = g.op("Div", _c_float(g, 1.0), sc)
    return g.op("Mul", spec2, inv)


def sym_irfft2_ortho(g, ri):
    shp = g.op("Shape", ri)
    H = g.op("Gather", shp, _c_int(g, 2), axis_i=0)
    Fq = g.op("Gather", shp, _c_int(g, 3), axis_i=0)
    two = _c_int(g, 2)
    W = g.op("Mul", g.op("Sub", Fq, _c_int(g, 1)), two)
    # 2D Hermitian mirror: for kw in F..W-1, S[kh, W-q] = conj(S[-kh mod H, q]).
    start = g.op("Sub", Fq, two)
    idx_tail = g.op("Range", start, _c_int(g, 0), _c_int(g, -1))
    Hm1 = g.op("Sub", H, _c_int(g, 1))
    idx_h_rest = g.op("Range", Hm1, _c_int(g, 0), _c_int(g, -1))  # H-1..1
    zero1 = g.op("Unsqueeze", _c_int(g, 0), _c_int_list(g, [0]))
    idx_h = g.op("Concat", zero1, idx_h_rest, axis_i=0)  # 0,H-1,...,1
    spec_h = g.op("Gather", ri, idx_h, axis_i=2)
    tail = g.op("Gather", spec_h, idx_tail, axis_i=3)
    tail = g.op("Mul", tail, _c_float_list(g, [1.0, -1.0]))
    full = g.op("Concat", ri, tail, axis_i=3)
    s1 = g.op("DFT", full, W, _c_int(g, 3), inverse_i=1)
    s2 = g.op("DFT", s1, H, _c_int(g, 2), inverse_i=1)
    Hf = g.op("Cast", H, to_i=1)
    Wf = g.op("Cast", W, to_i=1)
    sc = g.op("Sqrt", g.op("Mul", Hf, Wf))
    out5 = g.op("Mul", s2, sc)
    return g.op("Gather", out5, _c_int(g, 0), axis_i=4)


torch.onnx.register_custom_op_symbolic("p14onnx::rfft2_ortho", sym_rfft2_ortho, 20)
torch.onnx.register_custom_op_symbolic("p14onnx::irfft2_ortho", sym_irfft2_ortho, 20)


# ---------------------------------------------------------------------------
# numerically equivalent export-time FDFEF / SimpleSSM forward
# ---------------------------------------------------------------------------
def fdfef_forward_export(self, x):
    if getattr(self, "bands", False):
        raise NotImplementedError("P14 ONNX export supports FDFEF bands=False only")
    out_dtype = x.dtype
    x_fp32 = x.float()
    spec = torch.ops.p14onnx.rfft2_ortho(x_fp32)  # [B,C,H,F,2]
    re, im = spec[..., 0], spec[..., 1]
    magnitude = torch.sqrt(re * re + im * im)
    amp_gate = self.amp_conv(magnitude)
    magnitude_enhanced = magnitude * (1.0 + amp_gate)
    phase_delta = self.phase_conv(magnitude)
    phase = torch.atan2(im, re)
    phase_enhanced = phase + 0.1 * torch.tanh(phase_delta)
    re_e = magnitude_enhanced * torch.cos(phase_enhanced)
    im_e = magnitude_enhanced * torch.sin(phase_enhanced)
    ri = torch.stack([re_e, im_e], dim=-1)
    x_freq = torch.ops.p14onnx.irfft2_ortho(ri).to(out_dtype)
    fused = self.spatial_fuse(torch.cat([x, x_freq], dim=1))
    return x + fused


SCAN_STEPS = [1 << k for k in range(17)]  # supports L <= 131072 tokens (up to 4K input)


def _reverse_time(t):
    # gather-based reverse; avoids ONNX Slice negative steps and stays dynamic in L
    pos = torch.cumsum(torch.ones_like(t[:1, :, :1]), dim=1).long()
    Lval = pos.max(dim=1, keepdim=True).values
    idx = (Lval - pos).reshape(-1)
    return torch.index_select(t, 1, idx)


def _scan_fast(self, x_seq, in_proj, A_log, B_proj, C_proj, D, out_proj, reverse=False):
    if reverse:
        x_seq = _reverse_time(x_seq)
    xz = in_proj(x_seq)
    x_in, z = xz.chunk(2, dim=-1)
    B_t = B_proj(x_in)
    C_t = C_proj(x_in)
    A_bar = torch.exp(-torch.exp(A_log))
    Dn, S = A_bar.shape
    u = x_in.unsqueeze(-1) * B_t.unsqueeze(-2)  # [B,L,D,S]
    A_cur = A_bar.view(1, 1, Dn, S) * torch.ones_like(x_in[:1, :, :1]).unsqueeze(-1)
    pos = torch.cumsum(torch.ones_like(x_in[:1, :, :1]), dim=1)  # [1,L,1], 1..L
    B_cur = u
    for k in SCAN_STEPS:
        idx = (pos.reshape(-1).long() - (k + 1)).clamp_min(0)
        B_left = torch.index_select(B_cur, 1, idx)
        A_left = torch.index_select(A_cur, 1, idx)
        mask = (pos > k).to(dtype=x_in.dtype).unsqueeze(-1)  # [1,L,1,1]
        B_left = B_left * mask
        A_left = A_left * mask + (1.0 - mask)
        B_cur = B_cur + A_cur * B_left
        A_cur = A_cur * A_left
    h = B_cur
    y = (h * C_t.unsqueeze(2)).sum(dim=-1) + D * x_in
    y = y * F.silu(z)
    y = out_proj(y)
    if reverse:
        y = _reverse_time(y)
    return y


def ssm_forward_export(self, x):
    B, C, H, W = x.shape
    x_seq = x.flatten(2).transpose(1, 2)
    y_fwd = _scan_fast(self, x_seq, self.in_proj, self.A_log, self.B_proj,
                       self.C_proj, self.D, self.out_proj, reverse=False)
    if not self.bidirectional:
        y = y_fwd
    else:
        y_bwd = _scan_fast(self, x_seq, self.in_proj_r, self.A_log_r,
                           self.B_proj_r, self.C_proj_r, self.D_r,
                           self.out_proj_r, reverse=True)
        y = 0.5 * (y_fwd + y_bwd)
    y = y.transpose(1, 2).reshape(B, C, H, W)
    return x + y


# ---------------------------------------------------------------------------
# P14 heads / gate (identical module layout to the repo probe scripts)
# ---------------------------------------------------------------------------
class GatedStyleHead(nn.Module):
    def __init__(self, d_in: int, hid: int = 256):
        super().__init__()
        self.style = nn.Sequential(
            nn.Linear(d_in, hid), nn.SiLU(inplace=True), nn.Dropout(0.1),
            nn.Linear(hid, hid // 2), nn.SiLU(inplace=True), nn.Dropout(0.1),
            nn.Linear(hid // 2, 12))

    def forward(self, x):
        return self.style(x)


class LowRankStyleHead(nn.Module):
    def __init__(self, d_in: int, basis: Tensor, hid: int = 256):
        super().__init__()
        self.register_buffer("basis", basis.float().contiguous())
        k = basis.shape[1]
        self.net = nn.Sequential(
            nn.Linear(d_in, hid), nn.SiLU(inplace=True), nn.Dropout(0.1),
            nn.Linear(hid, hid // 2), nn.SiLU(inplace=True), nn.Dropout(0.1),
            nn.Linear(hid // 2, k))

    def forward(self, x):
        return self.net(x) @ self.basis.t()


class DomainClf(nn.Module):
    def __init__(self, d_in: int, hid: int = 256, n_cls: int = 3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hid), nn.SiLU(inplace=True), nn.Dropout(0.2),
            nn.Linear(hid, hid // 2), nn.SiLU(inplace=True), nn.Dropout(0.2),
            nn.Linear(hid // 2, n_cls))

    def forward(self, x):
        return self.net(x)


def img_stats(x: Tensor) -> Tensor:
    x = x.float()
    mean = x.mean(dim=(2, 3))
    std = x.std(dim=(2, 3))
    luma = 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]
    lmean = luma.mean(dim=(1, 2))
    lstd = luma.std(dim=(1, 2))
    mx = x.max(dim=1).values
    mn = x.min(dim=1).values
    sat = (mx - mn) / mx.clamp_min(1e-4)
    dark = mn.mean(dim=(1, 2))
    gx = luma[:, :, 1:] - luma[:, :, :-1]
    gy = luma[:, 1:, :] - luma[:, :-1, :]
    grad = (gx.abs().mean(dim=(1, 2)) + gy.abs().mean(dim=(1, 2))) * 0.5
    rg = mean[:, 0] / mean[:, 1].clamp_min(1e-4)
    bg = mean[:, 2] / mean[:, 1].clamp_min(1e-4)
    return torch.stack([mean[:, 0], mean[:, 1], mean[:, 2],
                        std[:, 0], std[:, 1], std[:, 2],
                        lmean, lstd, sat.mean(dim=(1, 2)), sat.std(dim=(1, 2)),
                        dark, grad, rg, bg], dim=1)


class P14Onnx(nn.Module):
    def __init__(self, base: nn.Module, heads: dict[str, nn.Module],
                 clfs: list[nn.Module], xm: Tensor, xs: Tensor, tau: float = 0.8):
        super().__init__()
        self.base = base
        self.heads = nn.ModuleDict(heads)
        self.clfs = nn.ModuleList(clfs)
        self.register_buffer("xm", xm.float().view(1, -1))
        self.register_buffer("xs", xs.float().view(1, -1))
        self.tau = float(tau)

    def _backbone(self, x: Tensor):
        b = self.base
        net = b.net
        x1 = net.enc1(x)
        x2 = net.enc2(x1)
        e3_pre = net.enc3(x2)
        x3 = net.ssm(e3_pre) if net.use_ssm else e3_pre
        d = F.interpolate(x3, size=x2.shape[-2:], mode="bilinear", align_corners=False)
        d = net.dec2(torch.cat([d, x2], dim=1))
        d = F.interpolate(d, size=x1.shape[-2:], mode="bilinear", align_corners=False)
        d = net.dec1(torch.cat([d, x1], dim=1))
        d = F.interpolate(d, size=x.shape[-2:], mode="bilinear", align_corners=False)
        j = (x + 0.2 * torch.tanh(net.out(d))).clamp(0.0, 1.0)
        # FineSSMLite branch, config asserted in load_p14()
        M, bias, res = b.branch_params(x, j)
        bb, _, h, w = x.shape
        M_up = F.interpolate(M.flatten(0, 1), size=(h, w), mode="bilinear",
                             align_corners=False).view(bb, 3, 3, h, w)
        bias_up = F.interpolate(bias, size=(h, w), mode="bilinear", align_corners=False)
        jf = j.float()
        x_f = jf.permute(0, 2, 3, 1)
        out = torch.einsum("bhwj,bhwdj->bhwd", x_f, M_up.permute(0, 3, 4, 1, 2))
        out = out.permute(0, 3, 1, 2) + bias_up
        if res is not None:
            out = out + F.interpolate(res, size=(h, w), mode="bilinear", align_corners=False)
        out = out.clamp(0.0, 1.0)
        if getattr(b, "use_fadapter", False) or getattr(b, "use_dcnres", False):
            raise NotImplementedError("P14 export targets the NORES FineSSM branch")
        return out, (x1, x2, e3_pre)

    def _features(self, x: Tensor, y0: Tensor, acts) -> Tensor:
        b = self.base
        feats = []
        for a in acts:
            af = a.float()
            feats += [af.mean(dim=(2, 3)), af.std(dim=(2, 3))]
        size = b.stem_size
        xs = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
        fs = b.deg_stem(xs)
        # c and u from the same _features call (identical to separate calls)
        c, u = b._features(x, y0)
        if u is None:
            u = torch.zeros_like(fs)
        p = b.col_head(c).float()
        pm = p[:, :min(9, p.shape[1])]
        pb = p[:, 9:12]
        feats += [u.mean(dim=(2, 3)), u.std(dim=(2, 3)),
                  fs.mean(dim=(2, 3)), fs.std(dim=(2, 3)),
                  pm.mean(dim=(2, 3)), pm.std(dim=(2, 3))]
        if pb.shape[1] > 0:
            feats += [pb.mean(dim=(2, 3)), pb.std(dim=(2, 3))]
        feats += [img_stats(x)]
        return torch.cat(feats, dim=1).float()

    @staticmethod
    def _flip_w(x: Tensor) -> Tensor:
        # dynamic gather-based horizontal flip (avoids ONNX negative Slice steps)
        pos = torch.cumsum(torch.ones_like(x[:1, :1, :1, :]), dim=3).long()
        Wv = pos.max(dim=3, keepdim=True).values
        idx = (Wv - pos).reshape(-1)
        return torch.index_select(x, 3, idx)

    def forward(self, x: Tensor) -> Tensor:
        y0, acts = self._backbone(x)
        y0 = y0.float().clamp(0.0, 1.0)
        feats = self._features(x, y0, acts)
        xf = self._flip_w(x)
        yf0, _ = self._backbone(xf)
        yf = self._flip_w(yf0.float().clamp(0.0, 1.0))
        yt = (0.5 * (y0 + yf)).clamp(0.0, 1.0)
        z = (feats.float() - self.xm) / self.xs
        prob = None
        for clf in self.clfs:
            p = torch.softmax(clf(z).float(), dim=1)
            prob = p if prob is None else prob + p
        p = prob / float(len(self.clfs))
        pdom = p[:, 0] + p[:, 1]
        raw = None
        for _, head in self.heads.items():
            r = head(z)
            raw = r if raw is None else raw + r
        raw = raw / float(len(self.heads))
        b = yt.shape[0]
        eye = torch.eye(3, device=yt.device, dtype=torch.float32).view(1, 3, 3)
        M = eye + 0.8 * torch.tanh(raw[:, :9].view(b, 3, 3))
        bias = 0.3 * torch.tanh(raw[:, 9:12])
        styled = torch.einsum("bij,bjhw->bihw", M, yt.float()) + bias[:, :, None, None]
        styled = styled.clamp(0.0, 1.0)
        gate = (pdom >= self.tau).view(b, 1, 1, 1)
        return torch.where(gate, styled, yt).float()


def load_p14(root: Path, device: torch.device):
    ck = root / "checkpoints"
    base, meta, kwargs, n_param, _ = xbench.load_model(ck / "nores_best.pt", device)
    base.eval()
    for p in base.parameters():
        p.requires_grad_(False)
    flags = {
        "use_res": getattr(base, "use_res", None),
        "use_deg": getattr(base, "use_deg", None),
        "use_full": getattr(base, "use_full", None),
        "use_dcn": getattr(base, "use_dcn", None),
        "use_hybrid": getattr(base, "use_hybrid", None),
        "use_gate": getattr(base, "use_gate", None),
        "use_fadapter": getattr(base, "use_fadapter", None),
        "use_dcnres": getattr(base, "use_dcnres", None),
    }
    print(f"[p14-export] backbone params={n_param/1e6:.3f}M flags={flags}", flush=True)
    if flags["use_dcn"] or flags["use_hybrid"] or flags["use_fadapter"] or flags["use_dcnres"] or flags["use_gate"]:
        raise RuntimeError(f"Unexpected NORES branch flags: {flags}")

    c42 = torch.load(ck / "d3v2_nores_heads.pt", map_location="cpu", weights_only=False)
    c123 = torch.load(ck / "d3v2_nores_s123_heads.pt", map_location="cpu", weights_only=False)
    cex = torch.load(ck / "d4_nores_extra_heads.pt", map_location="cpu", weights_only=False)
    cd5 = torch.load(ck / "d5_nores_heads.pt", map_location="cpu", weights_only=False)
    cp9 = torch.load(ck / "p9_protect_heads.pt", map_location="cpu", weights_only=False)
    cgate = torch.load(ck / "gate_clf_ens.pt", map_location="cpu", weights_only=False)
    xm = torch.as_tensor(c42["xm"], dtype=torch.float32)
    xs = torch.as_tensor(c42["xs"], dtype=torch.float32)
    d_in = int(xm.numel())
    if d_in != 678:
        raise RuntimeError(f"expected d_in=678, got {d_in}")
    if not torch.allclose(xm, torch.as_tensor(cgate["xm"], dtype=torch.float32)):
        raise RuntimeError("gate xm differs from style xm")
    if not torch.allclose(xs, torch.as_tensor(cgate["xs"], dtype=torch.float32)):
        raise RuntimeError("gate xs differs from style xs")

    def load_head(mod, sd):
        mod.load_state_dict(sd, strict=True)
        mod.eval()
        return mod

    heads = {}
    heads["neg"] = load_head(GatedStyleHead(d_in, 256), cp9["neg"])
    s123 = {k: v for k, v in c123["methods"]["mlp"].items() if k.startswith("style.")}
    heads["mlp123"] = load_head(GatedStyleHead(d_in, 256), s123)
    heads["wide"] = load_head(GatedStyleHead(d_in, 512), cex["wide"])
    heads["pca"] = load_head(LowRankStyleHead(d_in, cex["basis"].float(), 256), cex["pca"])
    heads["mse"] = load_head(GatedStyleHead(d_in, 256), cd5["mse"])
    clfs = []
    for st in cgate["states"]:
        clf = DomainClf(d_in)
        clf.load_state_dict(st, strict=True)
        clf.eval()
        clfs.append(clf)
    for h in list(heads.values()) + clfs:
        for p in h.parameters():
            p.requires_grad_(False)
    wrapper = P14Onnx(base, heads, clfs, xm, xs, tau=0.8).to(device).eval()
    return wrapper


def load_p14_refit_v2(root: Path, device: torch.device, ckpt_path: Path | None = None,
                      heads_path: Path | None = None, tau: float = 0.8,
                      variant: str = "p14_refit_v2"):
    """Load a refit P14 variant: staged backbone + refit P14 heads/gate (stored in one file)."""
    ck = root / "checkpoints"
    if variant == "p14_refit_v3":
        ckpt_path = ckpt_path or (ck / "F_STAGED3_best.pt")
        heads_path = heads_path or (ck / "p14_refit_v3_heads.pt")
    else:
        ckpt_path = ckpt_path or (ck / "F_STAGED2_best.pt")
        heads_path = heads_path or (ck / "p14_refit_v2_heads.pt")
    base, meta, kwargs, n_param, _ = xbench.load_model(ckpt_path, device)
    base.eval()
    for p in base.parameters():
        p.requires_grad_(False)
    flags = {
        "use_dcn": getattr(base, "use_dcn", None), "use_hybrid": getattr(base, "use_hybrid", None),
        "use_gate": getattr(base, "use_gate", None), "use_fadapter": getattr(base, "use_fadapter", None),
        "use_dcnres": getattr(base, "use_dcnres", None),
    }
    print(f"[p14v2-export] backbone={ckpt_path.name} params={n_param/1e6:.3f}M flags={flags}", flush=True)
    if flags["use_dcn"] or flags["use_hybrid"] or flags["use_fadapter"] or flags["use_dcnres"] or flags["use_gate"]:
        raise RuntimeError(f"Unexpected NORES branch flags: {flags}")
    hc = torch.load(heads_path, map_location="cpu", weights_only=False)
    xm = torch.as_tensor(hc["xm"], dtype=torch.float32)
    xs = torch.as_tensor(hc["xs"], dtype=torch.float32)
    d_in = int(xm.numel())
    if d_in != 678:
        raise RuntimeError(f"expected d_in=678, got {d_in}")
    hs = hc["heads"]

    def load_head(mod, sd):
        mod.load_state_dict(sd, strict=True)
        mod.eval()
        return mod

    heads = {
        "neg": load_head(GatedStyleHead(d_in, 256), hs["neg"]),
        "mlp123": load_head(GatedStyleHead(d_in, 256), hs["mlp123"]),
        "wide": load_head(GatedStyleHead(d_in, 512), hs["wide"]),
        "pca": load_head(LowRankStyleHead(d_in, hc["basis"].float(), 256), hs["pca"]),
        "mse": load_head(GatedStyleHead(d_in, 256), hs["mse"]),
    }
    clfs = []
    for st in hc["gate"]["clfs"]:
        clf = DomainClf(d_in)
        clf.load_state_dict(st, strict=True)
        clf.eval()
        clfs.append(clf)
    for h in list(heads.values()) + clfs:
        for p in h.parameters():
            p.requires_grad_(False)
    wrapper = P14Onnx(base, heads, clfs, xm, xs, tau=tau).to(device).eval()
    return wrapper


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--variant", choices=["p14", "p14_refit_v2", "p14_refit_v3"], default="p14")
    ap.add_argument("--ckpt", type=Path, default=None)
    ap.add_argument("--heads", type=Path, default=None)
    ap.add_argument("--tau", type=float, default=0.8)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--dummy-h", type=int, default=128)
    ap.add_argument("--dummy-w", type=int, default=128)
    ap.add_argument("--opset", type=int, default=20)
    ap.add_argument("--skip-export", action="store_true")
    args = ap.parse_args()

    device = torch.device("cpu")
    if args.variant == "p14":
        wrapper = load_p14(args.root, device)
        if args.out is None:
            args.out = args.root / "exports" / "p14.onnx"
    else:
        wrapper = load_p14_refit_v2(args.root, device, args.ckpt, args.heads, args.tau,
                                    variant=args.variant)
        if args.out is None:
            args.out = args.root / "exports" / f"{args.variant}.onnx"
    args.out.parent.mkdir(parents=True, exist_ok=True)

    # Patch FDFEF / SimpleSSM to export-friendly equivalents for the whole graph.
    FDFEF.forward = fdfef_forward_export
    SimpleSSM.forward = ssm_forward_export

    dummy = torch.rand(1, 3, args.dummy_h, args.dummy_w, dtype=torch.float32)
    if not args.skip_export:
        t0 = time.time()
        tmp = args.out.with_suffix(".tmp.onnx")
        torch.onnx.export(
            wrapper, (dummy,), str(tmp), opset_version=args.opset,
            input_names=["image"], output_names=["output"],
            dynamo=False, do_constant_folding=True,
            dynamic_axes={"image": {0: "batch", 2: "height", 3: "width"},
                          "output": {0: "batch", 2: "height", 3: "width"}},
            training=torch.onnx.TrainingMode.EVAL,
        )
        tmp.replace(args.out)
        print(f"[p14-export] saved {args.out} ({args.out.stat().st_size/1e6:.2f} MB) "
              f"in {time.time()-t0:.1f}s", flush=True)

    # quick torch-vs-onnx sanity on the dummy input
    from onnxruntime import InferenceSession
    sess = InferenceSession(str(args.out), providers=["CPUExecutionProvider"])
    with torch.inference_mode():
        t1 = time.time(); y_torch = wrapper(dummy).numpy()
        t_torch = time.time() - t1
    t1 = time.time(); y_onnx = sess.run(None, {"image": dummy.numpy()})[0]
    t_onnx = time.time() - t1
    err = float(np.max(np.abs(y_torch - y_onnx)))
    print(f"[p14-export] sanity {dummy.shape}: max_abs_diff={err:.3e} "
          f"torch={t_torch:.2f}s onnx={t_onnx:.2f}s", flush=True)
    if err > 5e-4:
        raise SystemExit(f"ONNX mismatch too large: {err}")


if __name__ == "__main__":
    main()
