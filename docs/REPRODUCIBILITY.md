# Reproducibility

## Environment

- PyTorch 2.1.2, CUDA GPU (A100-40G / V100-16G in the original runs).
- `pip install -r requirements.txt` (torch, torchvision, numpy, opencv-python,
  Pillow, scipy, scikit-image, lpips, einops).
- Original HPC paths: project `/project/liuziang/ARC-Depth/phys_head`, data
  `/project/liuziang/datasets/enhance/enhance_dataset`, env
  `source /project/liuziang/ARC-Depth/scripts/hpc_env.sh`.

## Data

Place the paired dataset as described in `data/README.md`. The archive does
not include images. Prefixes in file names define groups (`video`, `uieb`,
`euvp_*`) and therefore the official 74/89/1189 weights.

## Training NORES

```bash
python scripts/train_enh_gpu.py \
  --data <data> --output runs/F_nores --epochs 30 --crop-size 256 \
  --batch-size 48 --lr 2e-4 --perceptual-weight 0.05 \
  --finessm --finessm-nores --finessm-ch 48 --finessm-grid 16 \
  --source-weight video=5 --init <Multi-V7-best.pt> --resume
```

Exact archived arguments: `configs/nores_run_config.json` and
`scripts/run_F_nores.sh`. Training takes ~3.5-4.3 h on one A100-40G
(~7-8 min/epoch).

## Style heads, ensemble, gate

- Full-image features are cached once by `probe_gated_style_full2.py`
  (15.6 GB `.pt` cache; excluded from the repo).
- Features for all heads/gate come from the frozen NORES; `xm`/`xs` live in
  `checkpoints/d3v2_nores_heads.pt`.
- Head training scripts: `probe_gated_style_full2.py` (single head + domain
  gate), `probe_style_extra.py` (wide/PCA), `probe_style_v2.py`/`v3.py`
  (ensembling), `probe_style_protect.py` + `probe_style_combo.py` (protected
  head), `probe_tta_style.py` (P14 inference recipe).
- Domain classifier: 5 seeds (`seed = 42 + 1000 + 97*k`), 3-class CE with class
  weights, 60 epochs, holdout 10%; ensemble probabilities averaged. Full
  implementation and artifact format: `probe_gate_val.py`.

## P14 evaluation

```bash
python scripts/probe_p14_fullmetrics.py \
  --data <data> --ckpt checkpoints/nores_best.pt \
  --heads42 checkpoints/d3v2_nores_heads.pt \
  --heads123 checkpoints/d3v2_nores_s123_heads.pt \
  --heads_extra checkpoints/d4_nores_extra_heads.pt \
  --heads_d5 checkpoints/d5_nores_heads.pt \
  --heads_p9 checkpoints/p9_protect_heads.pt \
  --d6_npz results/d6_nores.npz --tau 0.8 \
  --out results/p14_fullmetrics.json --npz results/p14_fullmetrics.npz
```

## P14.1 (EUVP gate-off)

Derived from the saved arrays, no re-inference:

```python
import numpy as np
d = np.load("results/p14_fullmetrics.npz", allow_pickle=True)
g = np.array([str(x) for x in d["groups"]])
open_ = (d["pdom"] >= 0.8) & (g != "euvp")
psnr = np.where(open_, d["final_psnr"], d["tta_psnr"])
```

Validation-side calibration is reproducible from `scripts/probe_gate_val.py` and
the artifacts in `results/gate_val_p14.{json,npz}`.

## FUSION control

`scripts/train_fusion_ours.py` follows `configs/fusion_ours_run_config.json`:
40 epochs, crop 256, batch 48, AdamW 2e-4 wd 1e-4, L1 + 0.1 grad + 0.05
perceptual, `video=5` sampling, AMP, seed 42; then `scripts/eval_fusion_ours.py`
runs the 7 metrics on the 1,352 test pairs. Note the official FUSION CBAM code
has a bug for `C=1` (`gate_channels // reduction_ratio == 0`); the copy in
`scripts/fusion_src/` already fixes it.

## SandBAR audit

`scripts/eval_external_sandbar.py` runs the official SandBAR inference
(reflect pad to multiple of 16, float32, full-resolution head, clamp) and writes
per-image PSNR. Leakage filtering uses SandBAR's `train.txt` (`data/sandbar_splits/`) and
`scripts/audit_sandbar_leak.py`; the effective clean subset is n=1066
(coral 74 / UIEB 9 / EUVP 983).
