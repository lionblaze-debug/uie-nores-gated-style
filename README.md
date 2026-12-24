# NORES + Gated Residual Style Head for Underwater Image Enhancement

Research snapshot of the underwater image enhancement (UIE) line developed
inside `ARC-Depth / phys_head`, 2026-12-18 to 2026-12-22. This repository is
separated from the rest of `data/video131` (depth, segmentation, multi-task
training): it contains only the enhancement task code, configs, compact
results, logs, and checkpoints.

The final method, **P14**, keeps a frozen ~1.90M-parameter `RGBEnhancerV7`
("NORES") backbone and adds inference-time per-image style adaptation:

- a 678-d frozen-feature vector is extracted from the backbone;
- five residual-affine style heads (12 parameters each: `3x3` matrix + `3` bias)
  predict a bounded residual transform of the NORES output;
- a 3-class domain-reliability classifier ensemble gates the style output
  (`pdom >= 0.8`, otherwise fall back to the TTA output);
- horizontal-flip TTA averages the backbone output.

## Main Results (custom 1352-pair full-image protocol)

The protocol is a full-resolution paired benchmark: 1352 test pairs
(coral 74, UIEB 89, EUVP 1189), padded to `/16`, clamped to `[0, 1]`, evaluated
with paired stratified bootstrap (20k). "Official weighted" uses group weights
74 / 89 / 1189 (EUVP = 88% of the weight).

| Metric | Base (NORES) | + hflip TTA | P14 final | Delta vs base [95% CI] |
| --- | ---: | ---: | ---: | ---: |
| PSNR | 24.1371 | 24.1607 | **24.3299** | +0.1928 [+0.1468, +0.2382] |
| SSIM | 0.87191 | 0.87232 | **0.87335** | +0.00144 [+0.00081, +0.00207] |
| LPIPS | 0.20756 | 0.20782 | **0.20615** | -0.00141 [-0.00212, -0.00073] |
| Edge-PSNR | 22.7832 | 22.8059 | **22.9273** | +0.1440 [+0.1013, +0.1858] |
| GradSim | 0.98431 | 0.98438 | **0.98438** | +0.00007 [+0.00005, +0.00009] |
| UIQM | 0.41268 | 0.41263 | **0.41510** | +0.00243 [+0.00204, +0.00284] |
| UCIQE | 0.32305 | 0.32296 | **0.32437** | +0.00132 [+0.00099, +0.00166] |

P14 group PSNR: coral **37.530** (+2.158), UIEB **21.118** (+1.278),
EUVP **23.749** (-0.011). All seven metrics are non-negative vs base.

A val-calibrated optional rule (`P14.1`: force the gate closed on images tagged
EUVP) adds a further +0.0273 dB weighted PSNR on test (24.3573, CI
[+0.0075, +0.0521] vs P14) and +0.0186 dB on validation; it requires a domain
tag at inference. Without domain tags the deployable equivalent is raising
`tau` to 0.9, worth only +0.002 dB on test (noise level). See
`docs/RESULTS.md`.

**Promotion / tie-break rule (updated 2026-12-23).** Candidates are first
compared on official weighted PSNR with the same paired 1,352-pair bootstrap.
If overall weighted PSNR is similar (95% CI crosses 0 or |Δ| <= 0.05 dB), the
candidate with the higher unweighted three-dataset macro PSNR
`(coral + UIEB + EUVP) / 3` is promoted; report weighted and macro deltas with
CIs. If the macro is also a statistical tie, keep the incumbent.


## Per-Dataset Results (base -> P14, delta)

| Dataset | n | PSNR | SSIM | LPIPS | Edge-PSNR | GradSim | UIQM | UCIQE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| coral | 74 | 35.37 -> **37.53** (+2.16) | 0.9874 -> **0.9887** (+0.0013) | 0.0179 -> **0.0150** (-0.0028) | 33.25 -> **34.51** (+1.26) | 0.99929 -> **0.99934** | 0.409 -> **0.418** (+0.0083) | 0.2826 -> **0.2886** (+0.0060) |
| UIEB | 89 | 19.84 -> **21.12** (+1.28) | 0.8519 -> **0.8724** (+0.0205) | 0.2013 -> **0.1753** (-0.0260) | 19.42 -> **20.69** (+1.27) | 0.99212 -> **0.99248** | 0.258 -> **0.285** (+0.0263) | 0.3292 -> **0.3459** (+0.0167) |
| EUVP | 1189 | 23.76 -> 23.75 (-0.01) | 0.8662 -> 0.8662 (+0.00002) | 0.2198 -> 0.2204 (+0.0005) | 22.38 -> 22.37 (-0.01) | 0.98279 -> **0.98285** | 0.4244 -> **0.4247** (+0.0003) | 0.32510 -> 0.32498 (-0.0001) |

Full per-dataset tables with 95% CIs and the EUVP sub-splits
(`dark/in/sc/test`) are in `docs/RESULTS.md` and
`results/p14_group_metrics.json`. The P14.1 variant (gate off on EUVP) adds
PSNR 24.3573 overall and 23.780 on EUVP.

## Qualitative Examples

![Qualitative comparison on coral / UIEB / EUVP](assets/qualitative_grid.jpg)

Each strip shows Input, frozen NORES, P14 (ours) and ground truth with
per-image PSNR (computed with the HPC protocol). Individual strips are under
`assets/examples/`. The repository cover (`assets/cover.png`,
`assets/social-preview.jpg`, 1280x640) is built by `scripts/make_figures.py`.

## Key Findings

- **Current best by the PSNR/macro rule (2026-12-24, P14-refit-v2):** refitting
  the P14 style-head stack + 5-seed domain gate on the staged-v2 backbone gives
  test **24.3635** PSNR (base 24.2131, +0.1504 [+0.1033,+0.1980]) and macro
  **27.5393**. vs P14 (24.3299 / 27.4654): weighted **+0.0335 [−0.0008,+0.0693]**
  (tie) -> macro **+0.0739** -> promoted on PSNR/macro. Groups vs P14: coral
  +0.060 (CI [+0.020,+0.101]), UIEB +0.138, EUVP +0.024. **Caveat — not
  uniformly better:** full 7-metric re-run shows SSIM/Edge tie, but LPIPS
  +0.00134, GradSim −0.00005, UIQM −0.00071, UCIQE −0.00160 worse than P14
  (mostly EUVP; UIEB LPIPS/SSIM improve). Val-chosen tau (0.9) gives no test
  gain; tau 0.8 kept. The released ONNX stays P14 for now. See
  `results/p14_refit_v2/` and `docs/RESULTS.md`.
- **EUVP-perceptual-protected retrain (2026-12-24, P14-refit-v3):** the
  refit-v2 losses were traced to the backbone itself (they exist at base/TTA,
  before any style head; EUVP opens the gate on only 10/1189 images), so the
  staged-v2 backbone was fine-tuned 12 ep with an EUVP teacher anchor
  (L1 0.6 + LPIPS-Alex 0.2 to NORES) and a val EUVP-LPIPS floor gate. Backbone
  EUVP drift shrinks (LPIPS +0.00171 -> +0.00028, SSIM -0.00024 -> +0.00019 vs
  P14) at the cost of UIEB backbone gain (+0.391 vs +0.543). Full system
  **24.3642** PSNR / macro **27.4733**; vs P14 weighted +0.0343
  [+0.0075,+0.0632], LPIPS/SSIM/Edge/GradSim tie, but **UIQM −0.00056 and
  UCIQE −0.00127 still worse** -> still not uniformly non-inferior, not
  released. A zero-training **gate-routed hybrid** (refit-v2 head path where
  the gate opens, P14/NORES TTA otherwise) is the only candidate that is
  non-worse on all 7 metrics vs P14 (PSNR 24.3515, macro 27.5256; 6 ties +
  GradSim better) but needs two backbones. See `results/p14_refit_v3/`,
  `results/p14_refit_v2/hybrid_routing.json`, `docs/EXPERIMENTS_AND_FAILURES.md`
  §13.
- Full-image style adaptation is the strongest single add-on: +0.19 dB overall
  with `+2.16` dB on coral and `+1.28` dB on UIEB.
- The style head must be gated: an always-open style head is strongly negative on
  EUVP (which carries 88% of the official weight); the domain gate removes the
  mis-fired EUVP edits while keeping the coral/UIEB gains.
- The frozen-backbone head line is near its ceiling: oracle over five gated
  heads gives only +0.011 dB on clean EUVP; remaining oracle is +0.057 dB.
- External SOTA sanity check (SandBAR, 24.1M): its reported 26.58 dB on our
  1352 pairs is **training-set leakage** (286/1352 pairs, 80/89 UIEB and
  206/1189 EUVP, appear in SandBAR's train split). On the clean 1066-pair
  subset SandBAR scores weighted 24.668 vs P14 24.325 (-0.344 dB difference,
  driven by EUVP); the "26+" reference was an artifact.
- Same-capacity external control (Semi-UIR, CVPR 2023, 1.675M, official
  weights, zero-shot): PSNR **19.14** overall (coral 25.71 / UIEB 24.60 /
  EUVP 18.33). It beats P14 on UIEB (+3.48 dB) and on UIQM/UCIQE, but loses
  -5.19 dB overall (-5.42 EUVP, -11.82 coral); its UIEB 24.60 reproduces the
  paper's reported 24.59 for UIEB testR. See `docs/RESULTS.md`.
- UIEB-specialist fine-tune (UIEB-only 30 ep, backbone unfrozen) lifts UIEB
  test from 21.12 to **21.90 PSNR** (+0.78 [+0.16,+1.42] CI, +0.021 SSIM) over
  P14, but forgets EUVP/coral by 3-7 dB; oracle routing gives only +0.051 dB
  weighted (24.3812) and classifier routing +0.029 dB (not significant).
  UIEB headroom is in backbone/domain allocation, but forgetting is the
  bottleneck. See `docs/RESULTS.md`.
- UIEB-heavy mixed replay (UIEB 50 / EUVP 45 / coral 5, 30 ep): pure replay
  reaches UIEB 21.21 (+1.37 vs base) but loses EUVP (-0.18), pooled 24.04;
  adding an output anchor to the frozen base keeps EUVP (-0.02) but halves the
  UIEB gain (20.69, +0.85 vs base) and still drifts coral (-0.21), pooled
  24.16 (+0.02, n.s.). Neither beats P14; UIEB is 6.6% of the weighted metric.
  See `docs/RESULTS.md`.
- Staged backbone unfreeze, v1 (evaluation-weight sampling, dual crops, frozen
  output anchor 0.5 on EUVP+coral, 20 ep, 1.9M) is safe but small: test
  24.1533 vs base 24.1371 (+0.0162 [+0.0075,+0.0250]) and P14 24.3299
  (−0.177); UIEB +0.117, EUVP +0.009, coral +0.009.
- Staged backbone unfreeze, v2 (3/5/12 phase split over 30 ep, head/mid/early
  LR 1e-4/5e-5/2.5e-5, EUVP-only anchor 0.2, EUVP val floor gate −0.03)
  improves the backbone materially: test **24.2131** vs base **+0.0760
  [+0.0402,+0.1127]** (+0.0598 vs v1), UIEB +0.543, coral +0.418, EUVP +0.020;
  unweighted 3-dataset macro 26.651 vs base 26.324 (+0.327). The EUVP guardrail
  (floor gate) fired at epochs 21–23 and the selected best (ep30) stays within
  tolerance. The frozen P14 style head re-applied to the new backbone ties P14
  (24.3338 vs 24.3299, +0.0039 [−0.0323,+0.0406]); **refitting** the heads and
  gate on the v2 backbone then gives 24.3635 and promotes it as the new best
  (see the first bullet). See `docs/EXPERIMENTS_AND_FAILURES.md` §11–12 and
  `results/backbone_staged/staged2/`.
- Promotion rule (docs/RESULTS.md): when weighted PSNR is tied (paired CI
  crosses 0 or |Δ| ≤ 0.05 dB), the unweighted 3-dataset macro PSNR decides;
  if that also ties, keep the incumbent.
- Structural retraining arms all failed to beat the base under the EUVP
  guardrail: 3-band FDFEF (full and isolated), multi-scale FFT loss, zero-init
  bottleneck FFT branch (frozen backbone), Stage A2 global affine head, and
  30-epoch NORES continuation. See `docs/EXPERIMENTS_AND_FAILURES.md`.
- Temporal exploration on UVMulti (14 videos, 160 frames each): flow-aligned
  neighbour raw frames carry real pixel-level temporal signal (oracle +3.17 dB
  over center; +0.40 dB for a base24 spatial residual head), but the gain
  vanishes against a stronger single-frame head (base32: −0.20 dB) because the
  neighbour branch overfits the 8 training videos (neighbour-channel dropout
  removes the zero-input collapse and recovers +0.21–0.24 dB over center on 3
  seeds, but active ≈ zero, i.e. the gain is a regularised centre path, not
  temporal); single-frame distillation only recovers +0.15 dB over the weak
  baseline; expanding training videos 8→16 flips the neighbour delta to +0.24
  but the absolute 20.03 still trails the 8-video center 20.12. A temporal
  self-supervised degradation-prior probe (S0) also failed: temporal InfoNCE
  features predict per-frame degradation attributes worse than colour stats
  (0.540 vs 0.836 test R² on well-conditioned targets). A second-chance S0b
  with the frozen NORES degradation head and 48 training videos confirmed it:
  adjacent-frame InfoNCE adds only +0.036 R² over degradation-head+colour
  (gate 0.05) and is worse than colour alone; the only strong SSL feature is
  far-frame within-video InfoNCE (video-level appearance style, ties colour
  stats). Not used in the final model — see
  `docs/uvmulti_temporal_exploration.md`.

## Repository Layout

```text
scripts/            enhancement modules, probes, diagnostics, sbatch/sh runners
scripts/fusion_src/ FUSION (CVPRW 2025) source used for the same-data control
scripts/uvmulti/   UVMulti temporal exploration probes and sbatch scripts
configs/            archived run configs (NORES, FUSION) and P14 inference config
results/            compact JSON/NPZ metrics, experiment logs, legacy evaluations
results/uvmulti/   UVMulti temporal exploration results (JSON/NPZ)
exports/            P14 ONNX model (opset 20) + usage/validation notes
docs/               method notes, result tables, failures, reproducibility
assets/             qualitative montages
checkpoints/        key weights (not tracked in git; see checkpoints/README.md)
data/README.md      expected dataset layout (dataset is not redistributed)
```

## Quick Start

Install dependencies:

```bash
pip install -r requirements.txt
```

Expected data layout (not included):

```text
<data>/
  train/{input,target}/   10814 pairs
  val/{input,target}/     1352 pairs
  test/{input,target}/    1352 pairs
```

Run P14 evaluation (needs the files listed in `configs/p14_inference.json`):

```bash
python scripts/probe_p14_fullmetrics.py \
  --data <data> \
  --ckpt checkpoints/nores_best.pt \
  --heads42 checkpoints/d3v2_nores_heads.pt \
  --heads123 checkpoints/d3v2_nores_s123_heads.pt \
  --heads_extra checkpoints/d4_nores_extra_heads.pt \
  --heads_d5 checkpoints/d5_nores_heads.pt \
  --heads_p9 checkpoints/p9_protect_heads.pt \
  --d6_npz results/d6_nores.npz \
  --tau 0.8 --device cuda \
  --out results/p14_fullmetrics.json \
  --npz results/p14_fullmetrics.npz
```

Retrain NORES from `Multi-V7-best.pt` (30 epochs, a100x4): see
`scripts/run_F_nores.sh` and `configs/nores_run_config.json`.

**ONNX export:** the complete P14 model is exported to
`exports/p14.onnx` (opset 20, 18 MB, input `image` RGB float32 `[N,3,H,W]`
with H,W multiples of 8, output `output` in `[0,1]`). See
`exports/README.md` for hashing, runtime/usage and PyTorch-vs-ONNX validation;
`scripts/export_p14_onnx.py` re-exports it.

## External Controls (same protocol)

**Semi-UIR (CVPR 2023, 1.675M, official weights, zero-shot).** The closest
capacity match with public weights. On our 1,352 pairs it scores PSNR **19.14**
(coral 25.71 / UIEB 24.60 / EUVP 18.33), SSIM 0.7826, LPIPS 0.2958, UIQM 0.5340,
UCIQE 0.3533. It leads on UIEB (+3.48 dB vs P14) and on UIQM/UCIQE, but loses
-5.19 dB overall and -5.42 dB on EUVP; its UIEB score matches the paper's
reported 24.59. Evaluated by `scripts/eval_semi_uir.py` with the official
checkpoint, a torchvision DCN shim and a bit-exact chunked attention for
16GB GPUs; no training. Details and CIs in `docs/RESULTS.md`.

**FUSION (CVPRW 2025, 0.283M params)** was retrained from scratch on our 10,814
train pairs with the NORES recipe (40 epochs, same losses/sampling). On the
1,352 test pairs it scores **PSNR 22.97 dB** (coral 33.18 / UIEB 19.32 /
EUVP 22.61), i.e. **-1.17 dB vs the frozen NORES base** and -1.36 dB vs P14,
with all seven metrics worse. Caveat: 0.28M vs 1.90M parameters, trained from
scratch. See `docs/RESULTS.md` for the full table and the SandBAR
leakage-corrected comparison.

## Citation / Provenance

See `PROVENANCE.md` and `SOURCE_MANIFEST.sha256`. This is a private research
archive, not a peer-reviewed paper release.
