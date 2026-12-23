# UVMulti temporal exploration (exploratory; not used in the final model)

Status: closed (2026-12-23). Question: does temporal information from adjacent
raw frames improve underwater image enhancement on top of the frozen NORES
backbone — and is any of it learnable by a **single-frame** model that could
later transfer to EUVP / UIEB?

Data: 14 videos (train 8: video1, 13, 22, 46, 63, 82, 119, 140; val 3: video4,
55, 108; test 3: video7, 23, 114), frames 00030–00189 (160 per video), 720x1280,
2,240 `(raw, enhanced-reference)` pairs, split by video. `raw` is the degraded
frame, `gt` is the dataset's enhanced reference (not a sensor ground truth).
The full UVMulti archive has 100 videos (70/10/20 split); only the 14-video
subset above was packaged for this study.

## Stage 0 — data audit (`uvmulti_stage0_audit.json`)

| split | raw→enh PSNR | raw gap1 PSNR | raw gap8 PSNR | enh gap1 PSNR | residual drift | residual cos |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| train (8) | 17.58 | 29.44 | 24.51 | 25.59 | 0.183 | 0.971 |
| val (3) | 16.34 | 28.05 | 23.30 | 24.88 | 0.165 | 0.984 |
| test (3) | 18.60 | 33.92 | 28.16 | 28.66 | 0.167 | 0.972 |

Temporal signal is present in raw frames (gap1 29–34 dB for a 2.4–10 dB
raw→enh gap), residual (`gt − raw`) is temporally smooth (cos > 0.97), and a
single-frame global-feature linear model of the residual has inconsistent R²
(per-video val R² ranges from −52 to +0.94), i.e. single-frame global colour
statistics alone do not determine the per-frame target.

## Stage 1A — temporal probe on global features (`stage1a_oracle.json`)

Frozen NORES `y0` + 678-dim global features, 12-dim residual affine head
(128 hidden), 4 arms × 3 seeds × 40 ep.

- Test PSNR: center 21.4023 ± 0.4015; nbr 21.4457 ± 0.4750
  (+0.0434 [−0.029, +0.117], per-frame win rate 54%); rand 20.5972 (−0.805);
  gtnbr 20.2960 (−1.106).
- Global-feature fusion does not read out temporal information (oracle is not
  positive) → probe read-out is the bottleneck.

## Stage 1B — spatially aligned temporal probe (`stage1b_oracle.json`)

Farneback (half-res) flow aligns neighbour raw/GT onto the centre frame
(warped neighbour raw PSNR to centre raw rises 25.9 → 35.5 dB; forward-backward
consistency masks). 14-channel input: `[y0, center raw, warp(raw t−1),
warp(raw t+1), mask−, mask+]`; residual U-Net (`SpatialHead`, base24 =
678,939 params), frozen `y0`, zero-init output, crop 256 / batch 32 / L1 /
AdamW 2e-4 cosine / 32 ep / 3 seeds (42, 43, 44); 2,212 triplets (train 1,264
/ val 474 / test 474); full-res val/test PSNR.

| arm | test PSNR | Δ vs center [95% CI] |
| --- | ---: | ---: |
| center | 19.4461 ± 0.2585 | — |
| nbr | 19.8509 ± 0.2435 | **+0.4048 [+0.3406, +0.4705]** |
| gtnbr (oracle) | 22.6187 ± 0.2691 | +3.1726 [+3.1055, +3.2405] |
| shuf (other-video) | 19.5732 ± 0.3310 | +0.1271 [+0.1027, +0.1510] |

nbr−shuf +0.2777 [+0.2100, +0.3443] (per-seed +0.754 / +0.012 / +0.067);
per-video nbr−center: video7 +1.333, video114 −0.175, video23 +0.057.
Spatial alignment exposes real pixel-level temporal information (oracle +3.17),
but the gain at this capacity is concentrated in video7 and nbr−shuf is
unstable across seeds.

## Stage 1C — stronger single-frame teacher (`uvmulti_stage1c_oracle.json`)

base32 (~1.2M params), 64 ep, 3 seeds, same recipe.

| arm | test PSNR | val PSNR | Δ vs center [95% CI] |
| --- | ---: | ---: | ---: |
| center | 20.1218 ± 0.4354 | 30.2412 | — |
| nbr | 19.9192 ± 0.3975 | 29.6301 | **−0.2026 [−0.2336, −0.1717]** |

Widening + longer training lifts single-frame center by +0.676 dB while nbr
only gains +0.068 dB; the Stage-1B +0.405 dB gain disappears against the
stronger single-frame baseline (all three test videos negative).

## Stage 2A — temporal teacher → single-frame student distillation (`stage2a_distill.json`)

base24 / 32 ep / seed 42; teacher = nbr (reproduces Stage 1B: 19.9629, +0.4511
vs center 19.5118); student = center input with `L1 + w·L1(pred, teacher_output)`.

| model | test PSNR | Δ vs center [95% CI] | val PSNR |
| --- | ---: | ---: | ---: |
| center | 19.5118 | — | 28.0273 |
| kd w=0.5 | 19.6653 | +0.1535 [+0.1094, +0.1994] | 27.9286 |
| kd w=1.0 | 19.6499 | +0.1381 [+0.1020, +0.1732] | 28.0573 |

The single-frame student absorbs ~34% of the teacher's +0.451 dB (single seed,
3 test videos, val does not improve, gain still concentrated in video7), and
remains −0.457 dB below the strong single-frame center (20.1218). Net gain
over a strong single-frame baseline: not established.

## Why the Stage-1B gain vanished — 2×2 factorial and neighbour ablation

2×2 factorial (seed 42, test PSNR; `uvmulti_fact_b24e64_oracle.json`,
`uvmulti_fact_b32e32_oracle.json`):

| config | center | nbr | nbr − center |
| --- | ---: | ---: | ---: |
| base24, 32 ep (Stage 1B) | 19.5118 | 19.9629 | +0.4511 |
| base24, 64 ep | 19.9955 | 20.2691 | +0.2736 |
| base32, 32 ep | 20.4459 | 19.7292 | −0.7167 |
| base32, 64 ep (Stage 1C) | 20.2280 | 19.7029 | −0.5251 |

→ the sign flip tracks **capacity** (base24 → base32), not epochs.

Neighbour-channel ablation (`neighbor_ablation.json`; Stage 1C base32/64,
mean of 3 seeds; PSNR):

| condition | test | val | train_sub |
| --- | ---: | ---: | ---: |
| center model | 20.1219 | 30.2409 | 34.1514 |
| nbr active | 19.9191 | 29.6300 | 34.8088 |
| nbr zero (neighbour channels zeroed) | 15.9320 | 19.9479 | 21.8483 |
| nbr shuf (other-video neighbours) | 18.1567 | 22.7368 | 25.1264 |
| nbr swap (t−1 ↔ t+1) | 19.9164 | 29.6409 | 34.8041 |

Sensitivity |active − zero| = 0.065 test / 0.068 train. Train-test gap is
14.03 dB for center vs 14.89 dB for nbr (+0.86 dB). Stage-2A teacher
(base24/32ep, seed42): active 19.9629, zero 13.3687, shuf 18.2772, swap
19.9654, sensitivity 0.1129; train 33.7184 vs zero 18.6908.

Interpretation: at base32 capacity the nbr branch overfits the 8 training
videos — it scores higher on train (+0.66), lower on test (−0.20), has a
larger generalisation gap, collapses when neighbours are zeroed (−3.99 dB)
or replaced by another video (−1.76 dB), and is nearly insensitive to swapping
prev/next (so it mostly uses neighbour appearance/pixels, not motion
direction). Neighbour pixels contain real temporally-aligned information
(oracle +3.17 dB), but a branch that consumes them generalises only when the
single-frame baseline is weak (base24); once the single-frame head is strong
(base32), the temporal branch is net negative.

## Causal follow-up: neighbour-channel dropout (job 5313363)

`run_uvmulti_causal_dropout.sbatch` / `probe_uvmulti_stage1c_teacher.py
--nbr-drop`: base32 / 64 ep / 3 seeds for nbr with per-sample neighbour-channel
dropout (zero channels 6:14 with probability p) p = 0.5 and p = 0.75.

| model | test PSNR | val PSNR | Δ vs 1C center (frame bootstrap) | Δ vs 1C nbr |
| --- | ---: | ---: | ---: | ---: |
| 1C nbr | 19.9192 ± 0.3975 | 29.6301 | −0.2026 [−0.2336,−0.1717] | — |
| nbr drop 0.50 | **20.3609 ± 0.4533** | 29.2641 | **+0.2391 [+0.2102,+0.2672]** (win 90.3%) | +0.4417 [+0.4281,+0.4550] |
| nbr drop 0.75 | **20.3287 ± 0.2539** | 29.0045 | **+0.2069 [+0.1859,+0.2278]** (win 82.9%) | +0.4095 [+0.3810,+0.4368] |

Seed-averaged per-video delta vs 1C center: drop50 video114 +0.134 / video23
+0.233 / video7 +0.350; drop75 +0.133 / +0.261 / +0.227 — all three test videos
positive (1C nbr was negative on all three). Seed-level deltas are noisy
(drop50 +0.558 / +1.020 / −0.861; drop75 −0.234 / +1.065 / −0.210; 2/3 and 1/3
seeds positive; seed-level diff SD ≈ 0.98 / 0.74), so with 3 seeds the effect
is directional, not seed-level significant. Val PSNR is below center while test
is above, shrinking the val-test gap (center 10.12 dB, nbr 9.71, drop50 8.90,
drop75 8.68). Results `results/uvmulti/uvmulti_causal_*`, summary
`results/uvmulti/uvmulti_causal_summary.md`.

Neighbour ablation of the dropout checkpoints (job 5316934, a100x4, 40 min;
mean 3 seeds, full-res PSNR; `results/uvmulti/causal_neighbor_ablation.json`):

| model | test active | test zero | test shuf | test swap | sens | val active | val zero | train active | train zero |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage 1C nbr | 19.9191 | 15.9320 | 18.1567 | 19.9164 | 0.0651 | 29.6300 | 19.9479 | 34.8088 | 21.8483 |
| nbr drop 0.50 | 20.3609 | 20.3401 | 19.3707 | 20.3623 | 0.0141 | 29.2641 | 29.3324 | 34.5249 | 34.3359 |
| nbr drop 0.75 | 20.3287 | 20.5474 | 19.7255 | 20.3264 | 0.0133 | 29.0045 | 29.2756 | 33.7885 | 34.3075 |

- Catastrophic neighbour dependence is removed: zero-input no longer collapses
  (Stage 1C nbr −3.99 test / −7.78 val / −12.96 train; drop50 ≈ 0 / +0.07 /
  −0.19; drop75 +0.22 / +0.27 / +0.52). Sensitivity drops 4.6× (0.065 →
  0.014 / 0.013); swap stays neutral; shuffled neighbours still cost ~1.0 dB.
- The recovered test gain is **not temporal**: with dropout active ≈ zero
  (drop50 +0.021, drop75 −0.219), and the zero-input model (20.34 / 20.55)
  already beats Stage 1C center (20.1218) by +0.22 / +0.43. Dropout regularises
  the centre-like residual path rather than unlocking a generalisable neighbour
  branch.
- Overall at base32/8 videos: neighbour signal exists in the data (oracle
  +3.17 dB) but no test-time temporal gain survives regularisation; the only
  positive temporal result (Stage 1B +0.40) exists solely against a weak
  base24 single-frame baseline. More training-video diversity (16–24+) is the
  remaining untested lever before closing the line.

## Training-video expansion: 8 → 16 (job 5320881)

Last lever after the dropout result: does more training-video diversity make the
unregularised nbr branch generalise? Added 8 train videos (video5, 24, 40, 62,
84, 100, 123, 137) to the original 8; val/test videos unchanged. Dataset: 22
videos (16/3/3), 3520 frames, 3476 triplets (train 2528 / val 474 / test 474).
Recipe identical to Stage 1C (base32, 64 ep, 3 seeds). To stay under the 500 GB
Lustre quota, the aligned cache skips prev_gt/next_gt (heads center,nbr only)
and old 14-video caches were removed.

| run | center test | center val | nbr test | nbr val | nbr − center [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stage 1C (8 train videos) | 20.1218 ± 0.4354 | 30.2412 | 19.9192 ± 0.3975 | 29.6301 | −0.2026 [−0.2336,−0.1717] |
| Ext16 (16 train videos) | 19.7938 ± 0.3803 | 25.4466 | 20.0327 ± 0.1994 | 25.9487 | **+0.2389 [+0.1845,+0.2936]** |

Per-seed test (center / nbr / delta): s42 19.2739 / 20.2478 / +0.9739; s43
19.9346 / 20.0831 / +0.1486; s44 20.1729 / 19.7672 / −0.4057 (seed-level SD
0.70, 2/3 positive, frame win rate 63.1%). Per-video nbr − center: video114
+0.630, video23 −0.466, video7 +0.553.

Reading: more video diversity flips nbr − center from −0.203 to +0.239
(+0.442 dB), consistent with the overfitting explanation, but absolute nbr
(20.033) still does not beat the 8-video center (20.122) or the dropout nbr
models (20.361 / 20.329); the center baseline itself drops (20.122 → 19.794,
val 30.24 → 25.45) on the fixed val/test sets when trained on 16 videos. No
robust, practically useful temporal gain over the strong single-frame baseline
(oracle +3.17 dB remains far away). Temporal line closed; P14 stays final.
Results `results/uvmulti/uvmulti_ext16_*`, summary
`results/uvmulti/uvmulti_ext16_summary.md`.

## S0 feasibility diagnostic: temporal self-supervised degradation probe (job 5326423)

Question (new framing): instead of feeding neighbour pixels to an enhancer, can
a *single-frame-usable degradation prior* be learned from temporal sequences
and improve on hand-crafted single-frame colour/gradient statistics? Pre-
registered gate: time − color ≥ 0.10 macro R² AND time − shuf ≥ 0.05 AND
color+time − color ≥ 0.05 AND supervised reference macro R² ≥ 0.50.

Setup: 22 videos (16/3/3) ×160 frames at 192×320; 13 per-frame targets
(psnr_raw_enh, res_luma_rms, luma/contrast/sat/grad log-ratios, opponent
colour shifts, dark-channel diff, RGB residual means, and a sequence-derived
`temporal_instability` from the aligned cache). Encoders: 0.9M CNN, adjacent-
frame InfoNCE (`enc_time`, 3 seeds), far-frame InfoNCE control (`enc_shuf`,
3 seeds), random init, supervised 12-attr reference (2 seeds); frozen features
→ ridge probe (val-selected alpha), test = held-out videos.

| method | macro R² (12 static, test) | macro R² (val) | well-conditioned 8 attrs (test) | temporal_instability R² |
| --- | ---: | ---: | ---: | ---: |
| color_stats (26-d) | **0.323** | 0.604 | **0.836** | −0.275 |
| enc_rand | −0.601 | 0.373 | 0.412 | −4.237 |
| enc_shuf_mean | −0.391 | 0.478 | 0.699 | −7.687 |
| enc_time_mean | **−1.025** | −0.050 | 0.540 | −7.659 |
| color + enc_time | −0.354 | 0.674 | 0.641 | −5.554 |
| enc_sup_mean | 0.028 | 0.324 | 0.703 | −5.704 |

Gate FAIL: time − color = −1.348, time − shuf = −0.634, color+time − color =
−0.677, sup macro R² = 0.028. The 12-target macro is dominated by ill-
conditioned targets (e.g. res_b_mean std 0.024); on the 8 well-conditioned
targets colour statistics already reach 0.84 test R² (psnr 0.94, op shifts
0.90/0.87, sat 0.90, dark_diff 0.97, res_r 0.94) while `enc_time` is lower on
almost all; InfoNCE loss (1.0 vs 2.2 for far-frame control) shows temporal
features were learned, but they do not linearly predict degradation better
than colour stats. `temporal_instability` is not single-frame predictable by
any encoder (R² < 0). Per the gate, S1 is stopped; P14 stays final. Summary
`results/uvmulti/s0_summary.md`, results `results/uvmulti/s0_results.json`,
`results/uvmulti/s0_attrs.npz`, script `scripts/uvmulti/s0_temporal_degradation_probe.py`.

## S0b: second chance + existing NORES degradation head (job 5327912)

Setup: 48 train videos (+ 3 val / 3 test = 54 videos × 160 = 8640 frames;
32 extra train videos streamed from a tar on HPC to avoid the 500k inode
quota). Added frozen NORES degradation-head features `U` (`deg_stem → deg_ssm
→ deg_norm`, 48ch mean+std = 96-d), online low-res (96×160 Farneback)
`temporal_instability`, and Spearman / within-video metrics besides R².
Encoders: 0.9M CNN, adjacent-frame InfoNCE (`enc_time`), far-frame control
(`enc_shuf`, |Δt|≥40), random, supervised reference (2 seeds), each 3 seeds
for InfoNCE.

| method (test R², held-out videos) | macro12 | val macro12 | well8 | well8 val | well8 ρ | instab ρ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| color_stats | 0.161 | 0.726 | **0.841** | 0.737 | **0.954** | 0.128 |
| U_deghead | −0.023 | 0.660 | 0.553 | 0.681 | 0.896 | −0.318 |
| U+color | 0.133 | 0.710 | 0.625 | 0.752 | 0.888 | −0.048 |
| enc_shuf_mean | 0.266 | 0.729 | 0.795 | 0.706 | 0.882 | 0.118 |
| enc_time_mean | −1.055 | 0.424 | **0.057** | 0.460 | 0.794 | 0.606 |
| U+color+time | 0.162 | 0.669 | 0.660 | 0.737 | 0.857 | 0.238 |
| U+color+shuf | **0.517** | **0.896** | **0.842** | **0.914** | 0.916 | −0.170 |
| enc_sup_mean | 0.366 | 0.715 | 0.764 | 0.725 | 0.904 | −0.196 |

- Gates: temporal adds over deg+color +0.036 (< 0.05) FAIL; time − color
  −0.785; time − shuf −0.738. Only `instab_predictable` flags true (best ρ
  0.676), but it is ρ-driven: test R² −4.15, within-video R² −3.34, and
  within-video color_stats already get ρ 0.42/0.35/0.44 and R² 0.41. Instability
  target scale shifts across splits (train std 0.0050 → test 0.0012), so the
  ρ mostly ranks the 3 test videos.
- U alone is weaker than color (0.553 vs 0.841; within-video R² 0.490 vs
  0.639); U+color is worse than color (0.625; within 0.286) because the 96-d
  frozen U overfits 48 training videos in a linear probe. Adding time over
  U+color gives +0.036 only and lowers val / within-video R².
- Far-frame `enc_shuf` is the only strong SSL feature (0.795); U+color+shuf
  ties color on well8 (+0.001, frame-bootstrap CI [−0.005,+0.007], within-video
  0.534 < 0.639) while its macro12 gain (0.161 → 0.517) comes from ill-
  conditioned targets (contrast_log, res_luma_rms). It encodes video-level
  appearance style, not frame-to-frame temporal dynamics.
- S0b still does not justify S1; temporal line closed, P14 remains final.
  Summary `results/uvmulti/s0b_summary.md`, `results/uvmulti/s0b_results.json`,
  `s0b_attrs.npz`, script `scripts/uvmulti/s0b_temporal_prior_probe.py`.

## Implications for EUVP / UIEB

No positive evidence yet that temporal learning can be transferred to EUVP or
UIEB single-frame models: (1) the +0.40 dB Stage-1B gain is erased by a
stronger single-frame head, (2) distillation to a single-frame student yields
+0.15 dB but only relative to the weak baseline and remains below the strong
single-frame baseline, (3) neighbour-channel dropout removes the base32
overfitting collapse but leaves active ≈ zero (no test-time temporal gain), and
the residual gain is just a better centre-like path, (4) the only dataset with
per-frame enhanced references and time-ordered video is UVMulti, while
EUVP/UIEB are independent still images without temporal neighbours. P14 remains
the final model.
