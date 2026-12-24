# Experiments and Failures

This file records the negative results that shaped the final P14 snapshot.
All numbers are on the custom 1,352-pair test protocol unless noted; the
official weighting is 74/89/1189 (EUVP 88%). Most ablations were screened on
validation first and only run on test when validation passed.

## 1. Backbone / structural arms

| Arm | Setup | Outcome |
| --- | --- | --- |
| Residual physics head (PhysLite) | physics consistency, TV, channel params | retired earlier; did not beat plain fineSSM |
| DCNRES | trainable depthwise residual adapter on NORES | +0.0304 dB pooled (24.1676) |
| Stage A diagnostics | shut FDFEF / SSM / check residual saturation | FDFEF on all 5 blocks contributes -3.75 dB when off; SSM only -0.23 dB but 36x slower inference; |tanh|>0.95 only 0.2%; ~50% of y0-GT MSE is bias, ~79% low-frequency energy |
| Stage A2 global affine head | output-space global affine on frozen NORES, 8 configs | failed guardrail: holdout EVUP delta < -0.01 in all configs; test sample mean +0.475 (coral +0.98 / UIEB +1.02 / EUVP -0.24), official weighted **-0.091** |
| 3-band FDFEF (full fine-tune) | +108K band gating params, 8ep all-param fine-tune lr 5e-5 | no epoch beat step-0 on val (base 24.262; best ep6 24.240); test 283 official weighted **-0.006** |
| 3-band FDFEF (isolated) | freeze 1.848M, train only 162.6K band gates, 6ep lr 2e-4 | 6/6 epochs below step-0 (24.262 -> 24.116..24.185); bands do drift 12.96% mean relative, max 54.2%, but train loss flat (0.1107 -> 0.1123) |
| Multi-scale FFT magnitude L1 | 0.1 * multiscale FFT magnitude L1, 8ep full fine-tune | all val checks below step-0 (best ep4 -0.047); coral/EUVP down, UIEB up; fail |
| Bottleneck zero-init FFT branch | 66K-param parallel branch on SSM, frozen backbone, 6ep | step-0 exact (max diff 0.0); 6/6 val below base, train loss not decreasing -> not learnable in this regime |
| NORES continuation | resume ep30 -> ep60 with lr 1e-4 | no epoch beat val loss 0.05633 (best 0.05669), no `best.pt`, test skipped; NORES converged at 30ep |

## 2. Style head / gating arms

- D3 crop-256 style head failed to transfer to full-image protocol; moved to
  full-image caching (D3-full).
- Ungated style head is negative on EUVP (e.g. mlp_ungated -0.026 dB pooled,
  UIEB positive, EUVP negative); hard/soft domain gate recovers coral/UIEB
  gains while closing EUVP.
- D4 OOF reliability predictor: reliability alone +0.069 dB; domain x
  reliability +0.125; weaker than the pure domain gate ensemble.
- Wide (`hid=512`) and PCA/low-rank heads did not outperform the standard MLP
  on their own; both entered the final 5-head ensemble as diversity members.
- P13 joint decoder+style fine-tune failed: base barely moved and gated output
  24.1697, below P14.
- P12 MSE fine-tune gave only +0.0096 dB; kept as a diversity member (`mse`).

## 3. Kept positive additions

| Component | Gain (test pooled) |
| --- | --- |
| Full-image style heads + domain gate (D3v2) | +0.11 to +0.13 dB (single head) |
| 5-head ensemble (D5/D6) | +0.160 dB |
| Protected head replace (P9/P10) | +0.168 dB |
| hflip TTA (P11) | +0.0235 dB standalone |
| **P14 combined** | **+0.1928 dB** |
| EUVP gate-off (P14.1, needs tag) | +0.0273 dB more |

## 4. Ceiling and diagnostics

- Oracle over base + five gated heads on clean EUVP: only +0.011 dB; remaining
  head-side oracle is +0.057 dB total (closing all EUVP misses +0.027, UIEB
  per-image oracle +0.030). UIEB reliability AUC is only 0.615.
- This bounds all "frozen NORES + output-head" improvements; only changing the
  backbone can move EUVP materially.
- 30-epoch continuation showed NORES val loss already at its best at ep30.

## 5. External SOTA audit

- SandBAR (24.1M): reported 26.58 dB pooled on our 1,352 was inflated by
  training leakage (286/1,352 pairs in its train split; leaked pairs score
  ~32-33 dB). On clean 1,066 pairs, SandBAR weighted 24.668 vs P14 24.325;
  the gap is entirely EUVP (-0.964), while P14 leads coral by +9.185.
- FUSION (0.28M CVPRW 2025) has no public checkpoint; FUSION source is bundled
  under `scripts/fusion_src/` for same-data retraining. The first run crashed
  on an official CBAM bug (`gate_channels // reduction_ratio == 0` for C=1);
  fixed with `max(1, ...)` and resubmitted.
- Same-data FUSION retrain (0.283M, 40 epochs, NORES recipe) completed
  2026-12-22 11:15: PSNR **22.9688** (coral 33.184 / UIEB 19.317 / EUVP 22.606),
  -1.168 dB vs NORES base and -1.361 dB vs P14; all 7 metrics and all 3 groups
  worse. Caveat: 0.28M vs 1.90M parameters and trained from scratch.
- Capacity scan (2026-12-22, params measured from official code):
  PUIE-Net 1.40M (Google-Drive weights unreachable here), Semi-UIR 1.675M
  (weights in repo, evaluated), WaterNet 1.09M (Dropbox weights unreachable),
  WWE-UIE 0.73M (fixed 256x256 inference, excluded), CWR 28-47M, FUnIE-GAN
  7.02M, Shallow-UWnet 0.22M, FiveA+ 9K, HCLR-Net (no runnable code).
- Semi-UIR official weights zero-shot (2026-12-22): PSNR **19.1440** (coral
  25.714 / UIEB 24.597 / EUVP 18.327), SSIM 0.7826, UIQM 0.5340, UCIQE 0.3533.
  Wins UIEB (+3.479 dB vs P14) and UIQM/UCIQE, loses overall -5.186 dB
  (EUVP -5.422, coral -11.816). UIEB 24.5966 matches paper testR 24.59
  (harness validation, no leakage signature). Full table in `RESULTS.md`.
- UIEB-specialist fine-tune (2026-12-22, job 5281653, 30 ep, 26 min):
  from `nores_best.pt`, all 1.902M params unfrozen, train only UIEB 712
  pairs. Val UIEB crop256 PSNR 20.4256 -> 22.3254 (+1.90, best ep30);
  test UIEB 89: PSNR **21.8956** (base 19.8398 / P14 21.1176, +0.778 over
  P14), SSIM 0.89317 (+0.0208), LPIPS 0.15018 (-0.0252), Edge-PSNR 21.4888
  (+0.800), UIQM 0.30109 (+0.0164), UCIQE 0.34695 (+0.0010). Severe
  forgetting: coral 30.354 (-7.18), EUVP 20.307 (-3.44), pooled 20.961.
  Oracle routing (+P14 elsewhere): weighted PSNR 24.3812 (+0.0512
  [+0.0108,+0.0926]); classifier routing (existing 3-class DomainClf)
  tau=0.99 best +0.0286 [-0.0113,+0.0695] (83 TP, 10 EUVP FP). Full tables
  in `RESULTS.md`; artifacts `results/uieb_expert_*`, `checkpoints/uieb_expert_best.pt`.
- UIEB-heavy mixed replay fine-tune (2026-12-22, jobs 5284036/5284037,
  30 ep, ~40 min each): from `nores_best.pt`, per epoch 30x48 = 1,440
  samples at UIEB 50 / EUVP 45 / coral 5, lr 1e-4 cosine, full-val weighted
  crop256 selection. A (no anchor): test PSNR 24.0403 (-0.097 vs base; UIEB
  21.205 +1.366, EUVP 23.580 -0.180, coral 34.844 -0.528). B (output anchor
  1.0 on EUVP/coral): test PSNR 24.1608 (+0.024 vs base, CI [-0.010,+0.059];
  UIEB 20.693 +0.853, EUVP 23.736 -0.024, coral 35.161 -0.211). Neither beats
  P14 (24.3299). Conclusion: anchor preserves EUVP but halves UIEB gain;
  coral still drifts; UIEB (6.6% weight) cannot lift weighted PSNR enough.
  Keep P14; see `RESULTS.md`.

## 6. UVMulti temporal exploration (exploratory, 2026-12-22/23)

Full detail in `docs/uvmulti_temporal_exploration.md`; artifacts under
`scripts/uvmulti/` and `results/uvmulti/`.

- Stage 0 audit (14 videos × 160 frames, 2,240 raw/enhanced-reference pairs):
  raw gap1 PSNR 29.4 / 28.1 / 33.9 dB; residual is temporally smooth (cos
  > 0.97); single-frame global features do not determine the residual (val R²
  inconsistent).
- Stage 1A (global features, residual affine head): nbr 21.4457 vs center
  21.4023 (+0.043, CI crosses 0); gtnbr 20.30 (oracle negative) — global
  read-out fails.
- Stage 1B (Farneback-aligned 14-channel residual U-Net, base24, 32 ep):
  center 19.4461, nbr 19.8509 (+0.405 [+0.341,+0.470]), gtnbr 22.6187
  (+3.173), shuf 19.5732 (+0.127). Temporal info exists (oracle +3.17) but
  gain concentrated in video7 and nbr−shuf unstable across seeds.
- Stage 1C (base32, 64 ep): center 20.1218, nbr 19.9192 (−0.203
  [−0.234,−0.172]); Stage-1B gain disappears against the stronger
  single-frame baseline.
- Stage 2A (nbr teacher → single-frame student, base24/32 ep/seed 42): kd 0.5
  **19.6653** (+0.154 vs center 19.5118), kd 1.0 19.6500 (+0.138); absorbs
  ~34% of teacher gain but val does not rise and still −0.46 below the strong
  single-frame center. (First run 5300342 was invalid: teacher was trained
  with zeroed neighbour inputs; fixed and rerun.)
- Diagnosis (2×2 factorial + neighbour ablation, `results/uvmulti/`): sign
  flip tracks capacity (base24 → base32), not epochs; base32 nbr has larger
  train-test gap (+0.86 dB), collapses with zeroed neighbours (19.92 → 15.93)
  and with other-video neighbours (18.16), nearly invariant to prev/next swap
  (19.92) → overfits the 8 training videos using neighbour appearance rather
  than motion.
- Causal follow-up (neighbour-channel dropout at training, base32/64ep/3 seeds,
  job 5313363): drop0.50 test **20.3609** (+0.239 [+0.210,+0.267] vs center
  20.1218; +0.442 vs 1C nbr), drop0.75 **20.3287** (+0.207 [+0.186,+0.228]);
  all three test videos positive on seed average. Seed-level variance is large
  (drop50 +0.56/+1.02/−0.86; drop75 −0.23/+1.06/−0.21), so with 3 seeds this
  is directional, not seed-level significant; val PSNR stays below center
  (29.26/29.00 vs 30.24), val-test gap shrinks by ~1.4 dB. Neighbour ablation
  (job 5316934): dropout removes the zero-input collapse (Stage 1C nbr test
  zero 15.93 / train zero 21.85; drop50 20.34 / 34.34; drop75 20.55 / 34.31),
  cuts neighbour sensitivity 4.6× (0.065 → 0.014/0.013), but active ≈ zero and
  zero-input already beats center (20.12) — the gain is a regularised
  centre-like path, not temporal. No generalisable test-time temporal gain at
  base32/8 videos.
- Training-video expansion 8 → 16 (job 5320881, adds video5,24,40,62,84,100,
  123,137; val/test fixed; base32/64ep/3 seeds): center 19.7938 (val 25.45),
  nbr 20.0327 (val 25.95), nbr − center **+0.2389 [+0.1845,+0.2936]**
  (per-seed +0.974/+0.149/−0.406; by video +0.630/−0.466/+0.553) — sign flips
  from −0.203 at 8 videos, consistent with overfitting, but absolute best
  (nbr 20.033) still below 8-video center 20.122 and dropout nbr 20.36/20.33;
  center also drops to 19.794. No robust practical temporal gain; P14 stays
  final. Results `results/uvmulti/uvmulti_ext16_*`.
- S0 temporal-prior probe (job 5326423, new framing: learn a single-frame
  degradation prior from sequences): 0.9M CNN adjacent-frame InfoNCE vs
  far-frame control / random / supervised reference, 13 per-frame targets on
  22 UVMulti videos. Gate failed: macro test R² color_stats 0.323 vs
  enc_time −1.025 (well-conditioned 8 attrs: 0.836 vs 0.540; far-frame control
  0.699); supervised reference macro 0.028 (<0.50); sequence-derived
  temporal_instability not single-frame predictable (R² < 0). InfoNCE learned
  temporal proximity (loss 1.0 vs 2.2) but features add nothing over colour
  statistics. S1 stopped; P14 stays final. See
  `docs/uvmulti_temporal_exploration.md`, `results/uvmulti/s0_*`.
- S0b second chance + frozen NORES degradation head `U` (job 5327912, 48
  train videos / 54 total, 8640 frames): color_stats well8 0.841, U 0.553,
  U+color 0.625, enc_time 0.057, enc_shuf 0.795, U+color+time 0.660,
  U+color+shuf 0.842, enc_sup 0.764. Time over deg+color adds only +0.036
  (gate 0.05; val and within-video R² both drop). Only `instab ρ` flagged
  (0.606–0.676) but test R² −4.15 and within-video R² −3.34; within-video
  color_stats ρ 0.42/0.35/0.44 already. Far-frame `enc_shuf` learns video-level
  appearance style, not temporal dynamics. S0b fails its gates; line closed,
  P14 stays final. Results `results/uvmulti/s0b_*`.
- Conclusion: no positive evidence yet that temporal learning transfers to
  EUVP/UIEB single-frame models; P14 stays final.

## 10. Staged backbone unfreeze (directions 1+2, job 5329518)

Goal: stop freezing the backbone; test a conservative staged unfreeze from
`runs/F_nores/best.pt` with evaluation-weight sampling and an output anchor.
Recipe (`scripts/finetune_backbone_staged.py`): phase 1 head+decoder only
(0.541M) for 5 ep; phase 2 + `net.enc3`/`net.ssm` (+1.093M) to ep 12; phase 3
+ `net.enc1/enc2` (+0.268M) to ep 20. Group LRs 3e-5 / 0.5× / 0.25× cosine to
2e-6; per epoch 16×48 crops-256 + 12×12 crops-512; sampling aligned with
evaluation weights (uieb/euvp/coral = 0.0656/0.8768/0.0546); anchor
0.5·L1(student, frozen NORES) on EUVP+coral only; EMA 0.99, best selected by
weighted val crop-256 PSNR. 20 epochs, 4039 s training, 1h25m job.

Best ep18 (EMA) val weighted 24.4066 (step0 24.3933; +0.013). Full-res test
1352: **24.1533** PSNR (base 24.1371, P14 24.3299), SSIM 0.87194 (base
0.87191, P14 0.87335). Delta vs base **+0.0162 [+0.0075,+0.0250]**; vs P14
−0.1766 [−0.2310,−0.1240]. Groups vs base: coral +0.0085 (35.380), UIEB
+0.1169 (19.957), EUVP +0.0091 (23.769).

Reading: safe (no forbidden forgetting) but tiny. Full backbone was only
unfrozen for the last 8 epochs at ≤7.5e-6 and the 0.5 anchor on 88%-weight EUVP
suppresses movement; each phase added ~+0.004–0.005 weighted. This proves
"staged unfreeze + aligned sampling + anchor" avoids collapse but a
conservative recipe cannot approach P14's +0.193 style-head gain. Next real
test needs stronger LR/longer full-backbone phase (or anchor-only on EUVP)
plus re-fitting the P14 style heads on the new backbone.
Artifacts: `results/backbone_staged/{history.json,test_summary.json,compare.json,test_pred_metrics.npz}`,
`scripts/finetune_backbone_staged.py`, `scripts/run_staged_unfreeze*.sbatch`.

## 11. Staged backbone unfreeze v2 (stronger LR, longer full-backbone phase, EUVP-only floor gate)

Follow-up to §10: v1 was safe but tiny (+0.016), so v2 raises the backbone
learning rate and time budget and moves the anchor off 88%-weight EUVP onto a
guardrail. Recipe (`scripts/finetune_backbone_staged.py`,
`scripts/run_staged_unfreeze_v2.sbatch`, job 5336850, 30 ep, 6207 s train,
1h59m): phase ratio 3/5/12 -> head only ep1-5, +enc3/ssm (mid) ep6-12,
+enc1/enc2 (early) ep13-30; group LR 1e-4 / 5e-5 / 2.5e-5 cosine to 2e-6;
sampling as before (uieb/euvp/coral 0.0658/0.8794/0.0548, 16x48@256 +
12x12@512 per epoch); output anchor on EUVP only, weight 0.2; EMA 0.99.
EUVP floor gate: an epoch is eligible to become best only if its EMA val
EUVP >= step0 EUVP - 0.03 (else fallback to best eligible and record
`euvp_ok=0`). step0 val weighted 24.3933 (coral 35.043 / UIEB 20.426 /
EUVP 24.027).

Trajectory: EMA val weighted rose to 24.4188 by ep4 (head-only), then plateaued
at 24.39-24.42 through the mid and early phases; the EUVP floor gate fired at
ep21-23 (EUVP 23.995-23.997), and the run ended at best ep30 val 24.4189
(coral 35.367 / UIEB 20.849 / EUVP 24.005; raw 24.4198). `best_euvp_floor_ok=True`.

Full-res test 1352 (base 24.1371, P14 24.3299, v1 24.1533):

| Model | PSNR | vs base | coral | UIEB | EUVP | macro | SSIM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base (NORES) | 24.1371 | — | 35.372 | 19.840 | 23.760 | 26.3237 | 0.87191 |
| v1 (20 ep) | 24.1533 | +0.0162 | 35.380 | 19.957 | 23.769 | 26.3686 | 0.87194 |
| **v2 backbone** | **24.2131** | **+0.0760 [+0.0402,+0.1127]** | 35.790 | 20.383 | 23.779 | 26.6507 | 0.87211 |
| v2 + frozen P14 heads+TTA+gate (job 5336882) | 24.3338 | +0.1967 | 37.363 | 21.168 | 23.760 | 27.4303 | 0.87299 |
| P14 (incumbent) | 24.3299 | +0.1928 | 37.530 | 21.118 | 23.749 | 27.4654 | 0.87335 |

- v2 vs v1: **+0.0598 [+0.0295,+0.0922]**; vs P14: −0.1169 [−0.1735,−0.0602].
- Group deltas vs base: coral **+0.418**, UIEB **+0.543**, EUVP +0.020.
  The improvement is concentrated in UIEB and coral; EUVP (88% of test weight)
  is nearly unchanged, so the weighted gain is +0.076.
- Re-applying the frozen P14 style heads/TTA/gate to the v2 backbone yields
  **24.3338**, vs P14 24.3299: +0.0039 CI [−0.0323,+0.0406] (tie by the
  promotion rule), macro 27.4303 vs 27.4654 (−0.035) -> P14 stays under the
  tie-break. Per-group vs P14: coral −0.167, UIEB +0.050, EUVP +0.011.
  Other v2+head metrics vs its base: SSIM +0.00089, LPIPS −0.00064, edge-PSNR
  +0.0956, UIQM +0.00245, UCIQE +0.00138.
- Reading: relaxing the freeze constraint does unlock real backbone gains
  (v2 clears the +0.05 threshold with CI > 0 and +0.33 macro), but the gains
  are mostly outside EUVP and are largely absorbed by the frozen style heads;
  the domain-gate/style-head stack (P14) still sums to the best weighted and
  macro score. If this line continues, the next step is direction 3/4 (stronger
  backbone / stronger teacher distillation) and re-fitting style heads on the
  v2 backbone rather than stacking the frozen P14 heads.
Artifacts: `results/backbone_staged/staged2/{history.json,test_summary.json,compare.json,test_pred_metrics.npz,staged2_p14_frozen.json,staged2_p14_frozen.npz,arc_STAGED2.log,arc_STG2P14.log}`,
`scripts/finetune_backbone_staged.py`, `scripts/run_staged_unfreeze_v2*.sbatch`,
`scripts/run_staged2_p14eval.sbatch`.

## 12. P14 style heads/gate refit on the staged-v2 backbone (positive, job 5348653)

Follow-up to §11: the frozen P14 heads on the v2 backbone only tied P14, so the
full P14 recipe was re-run on v2 features with `scripts/refit_p14_on_v2.py`:
cache of 2899 probe-train images (587 coral + 712 UIEB + 1600 sampled EUVP) +
1352 test with hflip TTA y0; 10% stratified holdout; mlp42 / mlp123 / wide /
pca(k=8) / mse (warm-start from mlp42, 8 ep MSE lr 2e-4) + OOF-weighted neg
(4 folds x 22 ep, weight 1 if OOF delta > 0.02 else 0.25) + 5-seed DomainClf
ensemble (60 ep). 1h55m on a V100 (cache build 6110 s, heads/OOF ~10 min).

Full-res 1352 test: base 24.2131 -> TTA 24.2363 -> ungated style 24.2700
(EUVP -0.113) -> **gated final 24.3635** (coral 37.589 / UIEB 21.255 /
EUVP 23.773; macro 27.5393; SSIM 0.87321). vs P14: weighted +0.0335
[−0.0008,+0.0693] (tie) and macro +0.0739 -> **P14-refit-v2 becomes the new
best under the promotion tie-break rule**. Group deltas vs P14: coral +0.060
[+0.020,+0.101], UIEB +0.138 [−0.183,+0.486], EUVP +0.024 [−0.007,+0.055].
Gate open on 165 test images (slightly fewer EUVP false opens than P14's 170).
Caveats: weighted delta CI crosses zero; gains are mostly coral/UIEB. Full
7-metric re-run (job 5351345) shows refit-v2 is NOT uniformly non-inferior:
SSIM (-0.00013) and Edge-PSNR (+0.023) are ties, PSNR +0.0335 (tie), but LPIPS
(+0.00134), GradSim (-0.00005), UIQM (-0.00071) and UCIQE (-0.00160) are worse
than P14 (LPIPS/UIQM losses concentrated in EUVP, while UIEB LPIPS/SSIM
improve). Val tau calibration (job 5351346) prefers 0.9 (+0.008 val weighted
over 0.8) but gives no test gain (24.3623 vs 24.3635); tau 0.8 kept. ONNX
export code supports `--variant p14_refit_v2` (exported and validated locally:
maxdiff 7.7e-6 on an open-gate UIEB image / 2.4e-7 closed on EUVP), but this
file was not released; the released successor is refit-v3 (§13). Artifacts:
`results/p14_refit_v2/`,
`scripts/refit_p14_on_v2.py`, `scripts/fullmetrics_refit_v2.py`,
`scripts/eval_refit_val_tau.py`, `scripts/run_refit_*.sbatch`.

## 13. EUVP-perceptual-protected retrain on the staged backbone (P14-refit-v3, job chain 5351775/5352103/5353677)

Root-cause diagnosis of §12's metric regression: the EUVP losses already exist
at the backbone output (refit-v2 vs P14, EUVP: base LPIPS +0.00171, UCIQE
-0.00170, UIQM -0.00079, SSIM -0.00024, PSNR +0.020; TTA nearly identical),
and EUVP opens the gate on only 10/1189 test images. Stricter gating or
EUVP-weighted heads therefore cannot fix it; the backbone has to be protected.

Recipe (`scripts/finetune_backbone_staged_v3.py`,
`scripts/run_staged_unfreeze_v3_protect.sbatch`): start from `runs/F_STAGED2`,
teacher anchor = `runs/F_nores`; 12 ep, phase ratio 2/3/7, LR 5e-5 / 2.5e-5 /
1.25e-5 cosine to 1e-6; sampling as v2; on EUVP add L1 anchor 0.6 + LPIPS-Alex
anchor 0.2 to the teacher; val selection keeps an epoch eligible only if EMA
val EUVP PSNR is within 0.03 dB and EMA val EUVP LPIPS within 0.0008 of the
teacher (EUVP LPIPS 0.21768 -> 0.21571 vs teacher 0.21517; gate passed from
ep7, selected ep8 val weighted 24.4381). 52 min on a V100.

Backbone-only 1352 test: 24.2115 (coral 35.741 / UIEB 20.231 / EUVP 23.792;
SSIM 0.87239) vs v2 24.2131 / 35.790 / 20.383 / 23.779: EUVP +0.013 and SSIM
+0.00028 recovered, UIEB -0.152 given back. Backbone EUVP deltas vs P14:
LPIPS +0.00171 -> +0.00028, SSIM -0.00024 -> +0.00019, UCIQE -0.00170 ->
-0.00104, UIQM -0.00079 -> -0.00046; UIEB base PSNR +0.543 -> +0.391.

Refit on the new backbone (job 5352103, cache 7930 s, 2h25m): base 24.2115 ->
TTA 24.2363 -> style 24.29? -> gated **final 24.3642** (coral 37.565 / UIEB
21.065 / EUVP 23.790; macro 27.4733; SSIM 0.87370; gate 5-seed acc ~0.981,
open 167 = coral 74 / UIEB 82 / EUVP 11). Full 7 metrics (job 5353677) vs P14:

| Metric | P14 | refit-v3 | Delta | 95% CI | verdict |
| --- | ---: | ---: | ---: | --- | --- |
| PSNR | 24.32994 | 24.36421 | +0.03427 | [+0.00745,+0.06318] | >0 but |Δ|<=0.05 tie |
| SSIM | 0.87335 | 0.87370 | +0.00035 | [-0.00003,+0.00075] | tie |
| LPIPS | 0.20615 | 0.20641 | +0.00026 | [-0.00017,+0.00067] | tie (fixed from +0.00134) |
| Edge-PSNR | 22.92729 | 22.94760 | +0.02031 | [-0.00103,+0.04263] | tie |
| GradSim | 0.98438 | 0.98439 | +0.00000 | [-0.00002,+0.00002] | tie |
| UIQM | 0.41510 | 0.41455 | -0.00056 | [-0.00077,-0.00036] | worse |
| UCIQE | 0.32437 | 0.32310 | -0.00127 | [-0.00153,-0.00100] | worse |

Under the PSNR/macro rule refit-v3 ties P14 on weighted PSNR (|Δ| <= 0.05 dB)
and edges macro by +0.0079, but LPIPS/SSIM are now ties while UIQM/UCIQE are
still worse (EUVP closed subset UCIQE -0.00108 from the backbone, UIEB style
heads UCIQE -0.0046), so it is not uniformly non-inferior.

Decision (2026-12-24): after weighing the single-backbone option against the
two-backbone hybrid, refit-v3 was **accepted as the released model** because it
is the strongest single-backbone candidate (PSNR +0.034, macro +0.008, LPIPS
and SSIM at parity with P14, only UIQM -0.00056 / UCIQE -0.00127 lower) and it
avoids the double-backbone cost of the hybrid. Exported and released as
`exports/p14_refit_v3.onnx` (18.02 MB, opset 20, sha256 42fb29e5...4e201;
PyTorch-vs-ONNX maxdiff 8.05e-6 open UIEB / 2.98e-7 closed EUVP, dynamic shapes
<= 3.5e-6; `results/p14_refit_v3/onnx_validation.json`). `exports/p14.onnx`
remains for the original P14.

Zero-training alternative: gate-routed hybrid (refit-v2 final where its gate
opens, P14/NORES TTA otherwise; `results/p14_refit_v2/hybrid_routing.json`)
scores weighted 24.35155 (+0.0216 [-0.0011,+0.0461] vs P14, tie), macro
27.5256, and is non-worse on all 7 metrics (6 ties, GradSim better) - but it
holds two backbones. Artifacts: `results/p14_refit_v3/`,
`results/backbone_staged/staged3/`, `scripts/finetune_backbone_staged_v3.py`,
`scripts/run_staged_unfreeze_v3_protect.sbatch`, `scripts/run_refit_p14_v3.sbatch`,
`scripts/run_refit_fullmetrics_v3.sbatch`.
