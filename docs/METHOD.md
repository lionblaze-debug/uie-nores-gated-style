# Method

## Backbone: NORES (`RGBEnhancerV7`, fineSSM, no residual physics head)

`scripts/train_rgb_v7.py` defines `RGBEnhancerV7`:

- encoder `enc1/enc2/enc3` and decoder `dec2/dec1`, each block containing
  `FDFEF` (frequency-domain feature enhancement with magnitude/phase 1x1
  gates over `rfft2`), residual convolution, and a SimpleSSM scan in the
  bottleneck (`enc3` resolution);
- `FineSSM` colour branch (48 channels, 16x16 grid, per-cell 3x3 colour
  matrices and bias, low-resolution maps upsampled) with `finessm_nores=True`
  in the final backbone;
- global residual output `clamp(y0 + 0.2 * tanh(out))`.

Training config of the final NORES (`configs/nores_run_config.json`):

- initialized from `Multi-V7-best.pt`, 30 epochs;
- crop 256, batch 48, AdamW lr 2e-4, `video=5` weighted sampling;
- loss = L1 + 0.1 * gradient + 0.05 * perceptual (VGG);
- 10,814 train pairs / 1,352 val pairs.

Test performance of NORES alone ("base"): PSNR 24.1371, SSIM 0.87191,
LPIPS 0.20756 on the 1,352-pair full-image protocol.

## Frozen-feature residual affine style heads

`scripts/probe_gated_style.py`:

- `features_and_y0(model, x)` runs the frozen backbone once and collects a
  678-d vector: mean/std of `enc1/enc2/enc3`, degradation-branch statistics
  (when present), colour-branch projections, and global image statistics;
- `GatedStyleHead(d_in=678, hid=256|512)` maps the standardized feature vector
  to 12 parameters:
  `M = I + 0.8 * tanh(raw[:9])`, `b = 0.3 * tanh(raw[9:12])`;
- `apply_style(y0, raw)` outputs `clamp(M @ y0 + b, 0, 1)` per image;
- heads are trained supervised on train-split pairs with an L1-style objective
  on the cached features (no backbone gradients).

An always-open style head is negative on EUVP (`mlp_dom_soft` vs `mlp_ungated`
in D3/D4). Two reliability mechanisms were studied:

1. **Domain-reliability gate** (`probe_gated_style_full2.py`): a 3-class
   classifier on frozen features predicts `coral / UIEB / EUVP`; `pdom =
   p(coral) + p(UIEB)`; the style residual is applied only when
   `pdom >= tau` (tau = 0.8), otherwise the TTA output is kept.
2. Per-image reliability (D4, `probe_style_extra.py`): OOF delta-PSNR
   supervision to predict whether the style head helps; it was weaker than the
   domain gate in combination.

## Ensemble and TTA (P14)

`configs/p14_inference.json` records the exact P14 recipe:

- 5 heads: `neg` (protected/negative-replaced, `p9_protect_heads.pt`),
  `mlp123` (seed-123 head), `wide` (hid=512), `pca` (low-rank basis),
  `mse` (MSE-trained head); the raw 12-d outputs are averaged;
- hflip TTA: `y_t = 0.5 * (y0(x) + flip(y0(flip(x))))`;
- domain gate from a 5-seed ensemble (`gate_clf_ens.pt`), tau = 0.8;
- final output `y_final = style(y_t)` if `pdom >= 0.8` else `y_t`.

## Optional EUVP gate-off rule (P14.1)

Gate calibration on the 1,352-image validation split (1190 EUVP) showed that
opened EUVP images are almost always harmful (val: 9 opens, style 21.24 dB vs
TTA 24.03 dB; test: 13 opens, style 22.16 dB vs TTA 25.00 dB). Forcing the gate
closed on EUVP improves weighted PSNR by +0.0186 dB (val) and +0.0273 dB
(test). This rule needs a domain tag at inference; the logit-only alternative
(tau = 0.9) only gains +0.002 dB on test.
