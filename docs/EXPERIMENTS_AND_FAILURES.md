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
