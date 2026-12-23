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
