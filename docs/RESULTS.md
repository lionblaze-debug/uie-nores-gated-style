# Results

## Protocol

- 1,352 full-resolution test pairs: coral 74, UIEB 89, EUVP 1,189
  (dark 552 / in 369 / sc 217 / test 51); output padded to multiple of 16 and
  cropped back; clamp [0, 1].
- "Official weighted" PSNR weights the group means by 74 / 89 / 1189
  (EUVP dominates at 88%). "Pooled" is the plain mean over the 1,352 pairs.
- Significance: paired stratified bootstrap, 20,000 resamples.
- Metrics: PSNR, SSIM, LPIPS (AlexNet), Edge-PSNR, GradSim, UIQM, UCIQE.
- Promotion / tie-break rule (updated 2026-12-23): a candidate must first be
  compared to the incumbent on official weighted PSNR (coral/UIEB/EUVP =
  74/89/1189) with the same 1,352-pair paired stratified bootstrap. If the
  overall weighted PSNR is similar (paired 95% CI crosses 0, or
  |Δ weighted| <= 0.05 dB), the candidate is promoted when its unweighted
  three-dataset macro PSNR `(PSNR_coral + PSNR_UIEB + PSNR_EUVP) / 3` is
  higher than the incumbent's. Always report both the weighted delta and the
  macro delta with paired CIs; if the macro is also a statistical tie the
  incumbent stays.

## P14 final metrics (base -> TTA -> final)

| Metric | Base | + hflip TTA | P14 final | Delta vs base [95% CI] |
| --- | ---: | ---: | ---: | ---: |
| PSNR | 24.13714 | 24.16068 | **24.32994** | +0.19281 [+0.14684, +0.23823] |
| SSIM | 0.87191 | 0.87232 | **0.87335** | +0.00144 [+0.00081, +0.00207] |
| LPIPS | 0.20756 | 0.20782 | **0.20615** | -0.00141 [-0.00212, -0.00073] |
| Edge-PSNR | 22.78324 | 22.80590 | **22.92729** | +0.14405 [+0.10128, +0.18582] |
| GradSim | 0.98431 | 0.98438 | **0.98438** | +0.00007 [+0.00005, +0.00009] |
| UIQM | 0.41268 | 0.41263 | **0.41510** | +0.00243 [+0.00204, +0.00284] |
| UCIQE | 0.32305 | 0.32296 | **0.32437** | +0.00132 [+0.00099, +0.00166] |

Group PSNR of P14 final: coral 37.530 (+2.158), UIEB 21.118 (+1.278),
EUVP 23.749 (-0.011). Group SSIM: 0.98867 / 0.87242 / 0.86624. Group LPIPS:
0.01505 / 0.17533 / 0.22035. Edge-PSNR: 34.507 / 20.689 / 22.374. GradSim:
0.99934 / 0.99248 / 0.98285. UIQM: 0.41751 / 0.28467 / 0.42472. UCIQE:
0.28857 / 0.34594 / 0.32498.

Per-image arrays: `results/p14_fullmetrics.npz` (`names`, `groups`, `pdom`,
`{base,tta,final}_{psnr,ssim,lpips,edge_psnr,grad_sim,uiqm,uciqe}`).


## Current best: P14-refit-v2 on the staged-v2 backbone (2026-12-24)

Backbone = staged v2 (`runs/F_STAGED2/best.pt`, base 24.2131). Same P14 recipe
re-trained on its features (probe-train = 587 coral + 712 UIEB + 1600 EUVP,
289 / 2610 stratified holdout; heads mlp42/mlp123/wide/pca/mse + OOF-weighted
neg; 5-seed DomainClf gate, tau 0.8; hflip TTA; evaluator and cache rebuilt by
`scripts/refit_p14_on_v2.py`, job 5348653, 1h55m). Full-res 1352 test:

| Model | PSNR | vs base [CI] | coral | UIEB | EUVP | macro | SSIM |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| NORES base | 24.1371 | — | 35.372 | 19.840 | 23.760 | 26.3237 | 0.87191 |
| P14 (previous best) | 24.3299 | +0.1928 | 37.530 | 21.118 | 23.749 | 27.4654 | 0.87335 |
| staged v2 backbone | 24.2131 | +0.0760 [+0.0402,+0.1127] | 35.790 | 20.383 | 23.779 | 26.6507 | 0.87211 |
| v2 + frozen P14 heads | 24.3338 | +0.1967 | 37.363 | 21.168 | 23.760 | 27.4303 | 0.87299 |
| **P14-refit-v2 (new best)** | **24.3635** | **+0.1504 [+0.1033,+0.1980]** | **37.589** | **21.255** | **23.773** | **27.5393** | 0.87321 |

- vs P14: weighted **+0.0335 CI [−0.0008,+0.0693]** (tie) -> macro
  **27.5393 vs 27.4654 (+0.0739)** -> **promoted** under the tie-break rule.
  Group deltas vs P14: coral +0.0598 (CI [+0.0203,+0.1008]), UIEB +0.1379
  (CI [−0.1826,+0.4863]), EUVP +0.0241 (CI [−0.0066,+0.0551]).
- Pipeline sanity: base 24.2131 and TTA 24.2363 reproduce the earlier frozen
  run exactly; ungated style 24.2700 (EUVP −0.113); gated final 24.3635.
- Gate: 5-seed ensemble test acc 98.4%; pdom>=0.8 on 165 test images
  (coral 74/74, UIEB 81/89, EUVP 10/1189); pdom correlates 0.988 with P14's.
  Head holdout PSNR: neg 26.114, mse 26.071, mlp42 25.986, pca 25.982,
  mlp123 25.972, wide 25.930.
- SSIM: 0.87321 overall (P14 0.87335) — UIEB higher (0.87396 vs 0.87242),
  EUVP slightly lower (0.86597 vs 0.86624), coral equal (0.98867).

### Full 7-metric suite vs P14 (job 5351345, from cache; tau 0.8)

| Metric | P14 final | P14-refit-v2 | Delta | Paired 95% CI | Verdict |
| --- | ---: | ---: | ---: | --- | --- |
| PSNR | 24.32994 | 24.36349 | +0.03355 | [−0.00088,+0.06940] | tie (higher mean) |
| SSIM | 0.87335 | 0.87321 | −0.00013 | [−0.00073,+0.00044] | tie |
| LPIPS | 0.20615 | 0.20749 | +0.00134 | [+0.00077,+0.00189] | **worse** |
| Edge-PSNR | 22.92729 | 22.95013 | +0.02284 | [−0.00388,+0.05065] | tie (higher mean) |
| GradSim | 0.98438 | 0.98433 | −0.00005 | [−0.00009,−0.00002] | **slightly worse** |
| UIQM | 0.41510 | 0.41440 | −0.00071 | [−0.00095,−0.00047] | **worse** |
| UCIQE | 0.32437 | 0.32277 | −0.00160 | [−0.00195,−0.00125] | **worse** |

- **Not uniformly non-inferior.** Refit-v2 trades perceptual/chroma metrics for
  PSNR/macro: LPIPS loss is concentrated in EUVP (+0.00168; UIEB improves
  −0.00236), UIQM loss in EUVP (−0.00085; coral +0.00098), UCIQE lower in all
  three groups; edge-PSNR improves on UIEB (+0.176) and is flat on EUVP (+0.014).
  Under the PSNR/macro promotion rule refit-v2 advances, but the released ONNX
  (`exports/p14.onnx`) stays P14 until a decision on the metric tradeoff.
- Val tau re-check (job 5351346, 1352 val): base 24.3259 / TTA 24.3473 /
  ungated style 24.3962 / tau 0.8 24.4685. Best val weighted tau = 0.9
  (24.4764, +0.0079 over 0.8; val macro best at 0.5). On test, tau 0.9 gives
  24.3623 / macro 27.5347 vs tau 0.8 24.3635 / 27.5393 — plateau, no real gain;
  keep tau = 0.8. Artifacts: `results/p14_refit_v2/p14_refit_v2_val_tau.*`.

Per-image arrays and compare: `results/p14_refit_v2/{p14_refit_v2.npz,compare.json,p14_refit_v2.json}`;
weights: `results/p14_refit_v2/p14_refit_v2_heads.pt`; full metrics:
`results/p14_refit_v2/p14_refit_v2_fullmetrics.{json,npz}`, `metrics_vs_p14.json`.


## Per-dataset metrics: base vs P14

Paired stratified bootstrap (20k) per group; `base` is frozen NORES, `P14` is
the gated 5-head ensemble + hflip TTA. Delta CIs that cross zero are not
significant; EUVP is the 88%-weight domain and is essentially unchanged
(P14 redistributes gains to coral/UIEB without losing EUVP PSNR).

### coral (n = 74, "video")

| Metric | Base | P14 | Delta [95% CI] |
| --- | ---: | ---: | ---: |
| PSNR | 35.3718 | **37.5296** | +2.1578 [+1.8733, +2.4589] |
| SSIM | 0.98741 | **0.98867** | +0.00127 [+0.00113, +0.00141] |
| LPIPS | 0.01786 | **0.01505** | -0.00281 [-0.00334, -0.00234] |
| Edge-PSNR | 33.2490 | **34.5075** | +1.2585 [+1.0624, +1.4648] |
| GradSim | 0.99929 | **0.99934** | +0.00005 [+0.00005, +0.00005] |
| UIQM | 0.40921 | **0.41751** | +0.00831 [+0.00748, +0.00916] |
| UCIQE | 0.28262 | **0.28857** | +0.00595 [+0.00525, +0.00660] |

### UIEB (n = 89)

| Metric | Base | P14 | Delta [95% CI] |
| --- | ---: | ---: | ---: |
| PSNR | 19.8398 | **21.1176** | +1.2778 [+0.7204, +1.8182] |
| SSIM | 0.85189 | **0.87242** | +0.02053 [+0.01263, +0.02900] |
| LPIPS | 0.20130 | **0.17533** | -0.02597 [-0.03609, -0.01622] |
| Edge-PSNR | 19.4162 | **20.6890** | +1.2728 [+0.7317, +1.7849] |
| GradSim | 0.99212 | **0.99248** | +0.00036 [+0.00022, +0.00051] |
| UIQM | 0.25841 | **0.28467** | +0.02627 [+0.02158, +0.03124] |
| UCIQE | 0.32924 | **0.34594** | +0.01671 [+0.01217, +0.02126] |

### EUVP (n = 1189; dark 552 / in 369 / sc 217 / test 51)

| Metric | Base | P14 | Delta [95% CI] |
| --- | ---: | ---: | ---: |
| PSNR | 23.7596 | 23.7489 | -0.0107 [-0.0391, +0.0124] |
| SSIM | 0.86622 | 0.86624 | +0.00002 [-0.00039, +0.00034] |
| LPIPS | 0.21983 | 0.22035 | +0.00052 [+0.00032, +0.00075] |
| Edge-PSNR | 22.3839 | 22.3741 | -0.0098 [-0.0367, +0.0119] |
| GradSim | 0.98279 | 0.98285 | +0.00005 [+0.00004, +0.00007] |
| UIQM | 0.42444 | 0.42472 | +0.00028 [+0.00004, +0.00057] |
| UCIQE | 0.32510 | 0.32498 | -0.00012 [-0.00028, +0.00004] |

EUVP PSNR by subset (base -> P14): `euvp_dark` 22.568 -> 22.584 (+0.016),
`euvp_in` 24.186 -> 24.141 (-0.045), `euvp_sc` 25.367 -> 25.363 (-0.004),
`euvp_test` 26.731 -> 26.655 (-0.076). On EUVP the gate is closed for almost
all images, so P14 final on EUVP is the hflip-TTA output; the small LPIPS
regression comes from TTA and the 13 EUVP gate opens.

Machine-readable values: `results/p14_group_metrics.json`.

### P14.1 per-dataset (gate off on EUVP)

| Dataset | PSNR | SSIM | LPIPS | Edge-PSNR | GradSim | UIQM | UCIQE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| coral | 37.5296 | 0.98867 | 0.01505 | 34.5075 | 0.99934 | 0.41751 | 0.28857 |
| UIEB | 21.1176 | 0.87242 | 0.17533 | 20.6890 | 0.99248 | 0.28467 | 0.34594 |
| EUVP | 23.7800 | 0.86666 | 0.22016 | 22.4037 | 0.98285 | 0.42439 | 0.32499 |

P14.1 only changes 13 EUVP images (gate opens removed); UIQM on EUVP drops
slightly (0.42472 -> 0.42439) while PSNR/SSIM/LPIPS/Edge-PSNR improve.

## P14.1: EUVP gate-off (val-selected rule)

| Metric | Base (weighted/pooled) | P14 final | P14.1 | Delta vs P14 |
| --- | ---: | ---: | ---: | ---: |
| PSNR (weighted) | 24.13714 | 24.32994 | **24.35727** | +0.02732, CI [+0.0075, +0.0521] |
| SSIM | 0.87191 | 0.87335 | **0.87372** | +0.00037 |
| LPIPS | 0.20756 | 0.20615 | **0.20599** | -0.00017 |
| Edge-PSNR | 22.78324 | 22.92729 | **22.95332** | +0.02603 |
| GradSim | 0.98431 | 0.98438 | **0.98439** | +0.00000 |
| UIQM | 0.41268 | 0.41510 | **0.41482** | -0.00029 (still +0.00214 vs base) |
| UCIQE | 0.32305 | 0.32437 | **0.32438** | +0.00001 |

Group PSNR: coral 37.530, UIEB 21.118, EUVP 23.780. PSNR vs base +0.2201
(CI [+0.1792, +0.2590]). Requires domain tag at inference; see `docs/METHOD.md`.

## Ablation ladder (1352 test, pooled PSNR unless noted)

| Stage | Description | PSNR | Delta vs base |
| --- | --- | ---: | ---: |
| NORES | frozen backbone base | 24.1372 | - |
| + DCNRES | trainable depthwise-conv residual adapter (+0.031) | 24.1676 | +0.0304 |
| D3v2 | single style MLP + domain gate (`mlp_dom_soft`) | 24.2485 | +0.1113 |
| D3v2 | gated head + domain gate (`gate_dom_soft`) | 24.2671 | +0.1299 |
| D5/D6 | 5-head ensemble + domain soft gate | 24.2968 | +0.1597 |
| P10 | protected head (`neg`) replaces mlp42, 5-head ensemble | 24.3047 | +0.1676 |
| P11 | hflip TTA on NORES base | 24.1607 | +0.0235 |
| **P14** | 5-head ensemble + TTA + domain gate tau=0.8 | **24.3299** | **+0.1928** |
| P14.1 | P14 + EUVP gate-off (needs domain tag) | **24.3573** | **+0.2201** |

D7 full-metric check of ens5 (24.2968): SSIM +0.0010, LPIPS -0.0016,
Edge-PSNR +0.1135, UIQM +0.0022, UCIQE +0.0012, GradSim unchanged. D8 on
`neg_repl42` (24.3047): PSNR +0.1676, SSIM +0.0010, LPIPS -0.0017,
Edge-PSNR +0.1202, UIQM +0.0025, UCIQE +0.0014.

## Gate calibration on validation (`results/gate_val_p14.json`)

- Validation 1,352 (coral 73 / UIEB 89 / EUVP 1190) weighted:
  base 24.2953 -> TTA 24.3113 -> style ungated 24.4441 -> tau=0.8 24.4899.
- Reproduced D6 `pdom` exactly (max abs diff 5.96e-8, gate agreement 100%).
- tau sweep is flat: 0.85 +0.0048, 0.90 +0.0081, 0.95 +0.0028, 0.99 -0.0001
  relative to tau=0.8; UIEB opening drops from 86.5% to 84.3% at 0.95 while
  EUVP opens only 0.8% at 0.8.
- EUVP opens are harmful on both splits (see `docs/METHOD.md`).

## External comparison: SandBAR (with leakage audit)

SandBAR (24.1M, 650 epochs, 4800 pairs) evaluated on the same 1,352 pairs:

| Subset | n | SandBAR weighted / pooled | P14 weighted / pooled |
| --- | ---: | ---: | ---: |
| All pairs (contaminated) | 1352 | pooled 26.58 (coral 28.34 / UIEB 32.14 / EUVP 26.06) | 24.33 |
| Clean only (no train overlap) | 1066 | weighted **24.668**, pooled **24.891** | weighted **24.325**, pooled **24.639** |
| Delta (P14 - SandBAR) | 1066 | -0.344 dB CI [-0.568, -0.130] | |

Leakage: 286/1352 pairs in SandBAR's `train.txt` (UIEB 80/89, EUVP 206/1189,
coral 0/74). Leaked pairs score 33.31 (UIEB) / 32.72 (EUVP) with SandBAR.
Clean-pair deltas (P14 - SandBAR): coral **+9.185** [+8.672, +9.697],
UIEB +0.025 (n=9, CI crosses 0), EUVP **-0.964** [-1.133, -0.799].

EUVP breakdown (P14 vs SandBAR, clean): `euvp_dark` 22.58 vs 22.17 (P14
slightly better), `euvp_in` 24.09 vs 25.34, `euvp_sc` 25.25 vs 28.55,
`euvp_test` 26.66 vs 30.95. The gap is on in/sc/test (n=514), not dark.

## Same-data FUSION control (completed 2026-12-22 11:15)

FUSION (CVPRW 2025, 0.283M params) was retrained from scratch on our 10,814
train pairs with the NORES recipe (`configs/fusion_ours_run_config.json`):
40 epochs, crop 256, batch 48, AdamW lr 2e-4 wd 1e-4, L1 + 0.1 grad + 0.05
perceptual, `video=5` sampling, AMP, seed 42. Best validation epoch was 36
(val L1 0.06411); training took 40 epochs at 3.2 min/epoch on one A100-40G,
then 7-metric evaluation on the 1,352 test pairs
(`results/fusion_ours_full.json/.npz`).

| Metric | FUSION (same data) | NORES base | P14 final | FUSION - NORES |
| --- | ---: | ---: | ---: | ---: |
| PSNR | 22.9688 | 24.1371 | **24.3299** | -1.1683 |
| SSIM | 0.84793 | 0.87191 | **0.87335** | -0.02398 |
| LPIPS | 0.23504 | 0.20756 | **0.20615** | +0.02749 |
| Edge-PSNR | 22.0602 | 22.7832 | **22.9273** | -0.7231 |
| GradSim | 0.98288 | 0.98431 | **0.98438** | -0.00143 |
| UIQM | 0.40823 | 0.41268 | **0.41510** | -0.00445 |
| UCIQE | 0.30941 | 0.32305 | **0.32437** | -0.01364 |

Group PSNR (FUSION vs NORES): coral 33.184 vs 35.372 (-2.188), UIEB 19.317 vs
19.840 (-0.523), EUVP 22.606 vs 23.760 (-1.153). All seven metrics and all
three groups are worse than the frozen NORES base, so under the identical
data/recipe the 0.28M FUSION architecture does not beat NORES or P14.
Caveat: FUSION has 6.7x fewer parameters (0.28M vs 1.90M) and is trained from
scratch; this is a same-recipe capacity/transfer control, not a full-capacity
test of the FUSION architecture.

## Same-capacity external control: Semi-UIR (CVPR 2023, 1.675M, official weights)

Semi-UIR (Huang et al., CVPR 2023) is the closest-capacity public UIE method
with released weights: `AIMnet` **1,675,299 params** (0.88x P14), official
`pretrained/model.pth` (epoch 200, sha256
`4ccf77a11685a972964bc12445b12b976537251a05f51b9ad5f800fd680b871b`, repo commit
`14eb75d`). Evaluated zero-shot on the same 1,352 test pairs with the same
harness (`scripts/eval_semi_uir.py`): official inference `AIMnet(x, la)` with
the classical multi-scale-Gaussian illumination map from
`estimate_illumination.py` (no extra weights), one forward pass, output clamped
to [0,1]. The repo's only heavy dependency, `mmcv.ops.modulated_deform_conv2d`
(groups=1, deform_groups=1, 3x3), is shimmed with
`torchvision.ops.deform_conv2d`; the original attention OOMs a 16GB V100 on the
1800x1350 UIEB images, so the K axis of `NonLocalSparseAttention` is looped in
slices (unit-tested bit-exact against the original module: max abs diff 0.0).
No training or fine-tuning of any kind.

| Metric | Semi-UIR (1.675M) | NORES base | P14 final | Semi-UIR - P14 [95% CI] |
| --- | ---: | ---: | ---: | ---: |
| PSNR | 19.1440 | 24.1371 | **24.3299** | -5.186 [-5.359, -5.009] |
| SSIM | 0.78257 | 0.87191 | **0.87335** | -0.0908 [-0.0946, -0.0870] |
| LPIPS | 0.29583 | 0.20756 | **0.20615** | +0.0897 [+0.0860, +0.0934] |
| Edge-PSNR | 18.5938 | 22.7832 | **22.9273** | -4.334 [-4.490, -4.173] |
| GradSim | 0.98205 | 0.98431 | **0.98438** | -0.00233 [-0.00275, -0.00198] |
| UIQM | **0.53402** | 0.41268 | 0.41510 | +0.1189 [+0.1161, +0.1217] |
| UCIQE | **0.35332** | 0.32305 | 0.32437 | +0.0290 [+0.0267, +0.0312] |

Group PSNR (Semi-UIR vs P14, paired stratified bootstrap 20k):

| Group | n | Semi-UIR | P14 | Delta [95% CI] |
| --- | ---: | ---: | ---: | ---: |
| coral | 74 | 25.714 | 37.530 | **-11.816** [-12.006, -11.621] |
| UIEB | 89 | **24.597** | 21.118 | **+3.479** [+2.701, +4.327] |
| EUVP | 1189 | 18.327 | 23.749 | **-5.422** [-5.611, -5.237] |

EUVP sub-splits (PSNR): `dark` 17.880, `in` 18.784, `sc` 18.629, `test`
18.575 (n=552/369/217/51). Semi-UIR group SSIM: 0.93594 / 0.91705 / 0.76296;
group UIQM: 0.53689 / 0.32147 / 0.54976; group UCIQE: 0.34717 / 0.35699 /
0.35342. Per-image arrays: `results/semiuir_full.npz`; paired contrasts:
`results/semiuir_full_compare.json`.

Reading:

- **Harness validation and leakage check (UIEB).** Semi-UIR scores 24.5966 on
  our 89 UIEB test pairs, reproducing the paper's reported testR (UIEB 90
  pairs) PSNR 24.59. That independently validates both the official checkpoint
  and our evaluation harness, and argues against UIEB-test leakage in training
  (paper Sec. 4.2: 1,600 labeled pairs = UIEB + synthetic in 1:1 ratio; 1,600
  unlabeled from EUVP unpaired). Training pair lists are not released, so a
  name-level overlap audit is not possible; EUVP/coral scores show no
  memorization signature.
- **Not competitive on the 88%-EUVP protocol**, despite equal capacity: -5.19
  dB overall, -5.42 on EUVP, -11.82 on coral. It wins only UIEB (+3.48 dB) and
  the no-reference UIQM/UCIQE (EUVP UIQM 0.5498 vs 0.4247 while PSNR is -5.4 dB
  lower, the over-enhancement signature). This is a domain-allocation effect:
  Semi-UIR is trained on UIEB + unlabeled EUVP, and even its EUVP UIQM is high
  while full-reference agreement is poor.
- **Consequence for the capacity argument:** the 1-2M band is no longer empty,
  and "more data/epochs on UIEB" does not buy the weighted protocol. Capacity
  alone does not explain FUSION (-1.17) or SandBAR (+0.34 on clean): training
  domain mix and the reliability gate matter more.
- Caveats: Semi-UIR's LSH attention draws a random rotation matrix per forward,
  so official single-pass inference is slightly stochastic (one pass reported
  here). 1.675M vs 1.90M parameters (0.88x). PUIE-Net (1.40M, ECCV 2022) and
  WaterNet (1.09M) weights are Google-Drive/Dropbox-only and were not
  retrievable from this environment; HCLR-Net (IJCV 2024) ships no runnable
  code (README + Baidu link); CWR's StyleGAN2 generator measures 27.98-46.85M
  params, FUnIE-GAN 7.02M, Shallow-UWnet 0.22M, FiveA+ 9K (all outside the
  band); WWE-UIE (0.73M) resizes every test set to 256x256 and was excluded as
  protocol-incompatible.

## UIEB-Specialist Fine-Tune (2026-12-22)

Question: frozen NORES + output heads had only +0.057 dB oracle left, and
UIEB is the weakest group (P14 21.118, base 19.840). If the gap is training
domain allocation rather than frozen-feature capacity, unfreezing the
backbone on UIEB data alone should recover a large part of it.

Protocol: start from `checkpoints/nores_best.pt` (1.902M, all params
trainable), train only on the 712 UIEB training pairs (crop 256, flip/rot
aug, batch 48), same recipe as NORES (`L1 + 0.1 grad + 0.05 perceptual`,
AdamW lr 1e-4 cosine to 5e-6, 30 epochs). Model selection uses the 89 UIEB
validation pairs (256 centre-crop PSNR); the final test pass uses
`pad_to /8`, clamp, no TTA and no style head, so it matches the P14 per-image
protocol.

Trajectory (val UIEB crop256 PSNR): step 0 **20.4256** -> ep1 21.3223 ->
ep3 21.7766 -> best **ep30 22.3254** (+1.90 dB). Full-resolution UIEB val:
**21.8976** PSNR / **0.89650** SSIM.

Test results on the 89 UIEB test pairs:

| Metric | NORES base | P14 | UIEB expert | Expert - P14 [95% CI] |
| --- | ---: | ---: | ---: | ---: |
| PSNR | 19.8398 | 21.1176 | **21.8956** | **+0.7780** [+0.164, +1.417] |
| SSIM | 0.85189 | 0.87242 | **0.89317** | **+0.02075** [+0.0123, +0.0301] |
| LPIPS | 0.20130 | 0.17533 | **0.15018** | **-0.02515** [-0.0352, -0.0151] |
| Edge-PSNR | 19.4162 | 20.6890 | **21.4888** | **+0.7998** [+0.191, +1.436] |
| GradSim | 0.99212 | 0.99248 | **0.99337** | **+0.00089** [+0.00061, +0.00121] |
| UIQM | 0.25841 | 0.28467 | **0.30109** | **+0.01642** [+0.0101, +0.0233] |
| UCIQE | 0.32924 | 0.34594 | 0.34695 | +0.00100 [-0.0036, +0.0056] |

Forgetting is severe without UIEB replay: the specialist drops to coral
30.354 (-7.176 vs P14) and EUVP 20.307 (-3.442 vs P14), pooled 20.961
(-3.369 vs P14, -3.176 vs NORES base).

Routing (P14 for non-UIEB, expert for UIEB):

| Route | PSNR weighted | Delta vs P14 [95% CI] | Routed set |
| --- | ---: | ---: | --- |
| Oracle tag (true UIEB only) | **24.3812** | **+0.0512** [+0.0108, +0.0926], p=0.012 | 89 UIEB |
| 3-class DomainClf, tau=0.5 | 24.3224 | -0.0075 [-0.0565, +0.0407] | 85 TP / 24 EUVP FP |
| 3-class DomainClf, tau=0.9 | 24.3537 | +0.0238 [-0.0176, +0.0659] | 83 TP / 14 EUVP FP |
| 3-class DomainClf, tau=0.99 | **24.3585** | **+0.0286** [-0.0113, +0.0695] | 83 TP / 10 EUVP FP |

Oracle-route 7-metric weighted deltas vs P14: SSIM **+0.00137**
[+0.00081, +0.00197], LPIPS **-0.00166** [-0.00232, -0.00101], Edge-PSNR
**+0.0527** [+0.0135, +0.0940], GradSim **+0.00006** [+0.00004, +0.00008],
UIQM **+0.00108** [+0.00067, +0.00153], UCIQE +0.00007 [-0.00024, +0.00037].
The classifier route improves SSIM by +0.00106 [+0.00056, +0.00161] and
LPIPS by -0.00127 due to the high precision of UIEB detections, while PSNR
sits inside noise because each false-positive EUVP image costs about 3.4 dB.

Reading:

- **UIEB headroom is real, and it is in the backbone/domain allocation**, not
  in the frozen-feature heads: a single-domain 30-epoch fine-tune gains +0.78
  PSNR / +0.021 SSIM / -0.025 LPIPS / +0.80 Edge-PSNR over P14 on UIEB.
- **However, one specialist cannot be used globally**: the forgetting on
  EUVP/coral is 3-7 dB, and the existing 3-class domain classifier has ~10-24
  false positives on EUVP at usable thresholds, which cancels the UIEB gain.
  Even with the oracle domain tag, the overall weighted gain is only +0.05 dB
  (UIEB is 6.6% of the weighted test set).
- **Next step, if UIEB is the goal**: mixed fine-tune with UIEB replay
  (UIEB-heavy sampling while keeping EUVP/coral in the batch) to obtain one
  checkpoint that raises UIEB without the forgetting penalty; or route with a
  much stricter UIEB detector calibrated on held-out domains. The current
  result is a clean upper bound on the specialist-only route.

Artifacts: `results/uieb_expert_fullmetrics.json` / `.npz` (89 UIEB test),
`results/uieb_expert_route_eval.json` (full 7-metric oracle/router tables),
`scripts/finetune_uieb_expert.py`, `scripts/eval_uieb_expert_metrics.py`,
checkpoint `checkpoints/uieb_expert_best.pt`.

## UIEB-Heavy Mixed Replay Fine-Tune (2026-12-22)

Follow-up to the UIEB specialist: replay the original domain mix during the
UIEB fine-tune so one backbone keeps EUVP/coral while lifting UIEB.

Setup: start from `checkpoints/nores_best.pt`, same recipe as the specialist
(`L1 + 0.1 grad + 0.05 perceptual`, crop 256, flip/rot, AdamW lr 1e-4 ->
5e-6 cosine, 30 epochs), but each epoch is 30 batches x 48 = 1,440 samples
drawn with replacement by `WeightedRandomSampler` at **UIEB 50% / EUVP 45% /
coral 5%** (about 720 UIEB, 648 EUVP, 72 coral per epoch). Two arms:

- **A (`runs/F_UIEB_RP_A`, job 5284036)**: replay only, `anchor_w=0`.
- **B (`runs/F_UIEB_RP_B`, job 5284037)**: replay + output anchor
  `anchor_w=1.0` on EUVP/coral samples:
  `L1(student(x), frozen_NORES(x))` so the old domains' predictions are pinned
  while UIEB samples (and batches) still drive adaptation.

Model selection uses a batched 256x256 centre-crop PSNR over the entire 1,352
validation pairs (coral 73 / UIEB 89 / EUVP 1,190), weighted by the official
74/89/1189 test weights. Test uses the full-resolution `pad_to /8` + clamp
protocol; PSNR/SSIM on all 1,352 test pairs.

### Validation trajectory (crop256 weighted PSNR)

| Arm | step 0 | best epoch | coral | UIEB | EUVP | weighted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A replay only | 24.3928 | 29 | 35.78 | 21.72 | 23.83 | 24.3412 (-0.052) |
| B replay + anchor 1.0 | 24.3928 | 21 | 35.40 | 21.00 | 24.00 | 24.4289 (+0.036) |

(step 0 groups: coral 35.0376, UIEB 20.4287, EUVP 24.0270.)

### Test results (1,352 pairs, full resolution)

| Model | PSNR | vs base | coral | UIEB | EUVP | SSIM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NORES base | 24.1371 | — | 35.372 | 19.840 | 23.760 | 0.87191 |
| P14 (best) | **24.3299** | +0.193 | **37.530** | **21.118** | 23.749 | **0.87335** |
| A replay only | 24.0403 | -0.0968 [-0.1611, -0.0335] | 34.844 | 21.205 | 23.580 | 0.87162 |
| B replay+anchor | 24.1608 | +0.0237 [-0.0101, +0.0587] | 35.161 | 20.693 | 23.736 | 0.87253 |

UIEB-only deltas vs base: A **+1.366** [+0.864, +1.885]; B **+0.853**
[+0.465, +1.280]. B vs P14: -0.169 overall, UIEB -0.424, coral -2.368,
EUVP -0.013. B SSIM beats base by +0.00062 but trails P14 by -0.00082.

Reading:

- **Output anchoring works as a forgetting brake but trades away UIEB gain.**
  On EUVP, A drifts -0.18 dB; B holds to -0.024 dB. On UIEB, A gains +1.37 vs
  base and B only +0.85; coral still drops -0.21 (B) / -0.53 (A). The shared
  backbone gradients make test-time-free 3-domain retention hard.
- **The weighted metric is EUVP-bound.** UIEB carries 6.6% of the weight, so
  even +1.4 dB on UIEB is worth +0.09 dB overall at best; any EUVP slip larger
  than 0.06 dB cancels it. Neither mixed recipe reaches P14 (+0.193), and B's
  overall +0.024 dB is inside noise. UIEB-only work cannot move the headline
  weighted score unless EUVP itself improves.
- **Decision (stops here for this line):** keep P14 as the final model. The
  UIEB specialist (+0.78 vs P14 on UIEB) and mixed replay (+0.85 vs base, EUVP
  preserved with anchor) establish that UIEB headroom is real but bounded by
  domain interference and its small protocol weight; further UIEB-only runs
  are not worth HPC time. A possible remaining check is re-fitting the P14
  style heads/gate on the B backbone, but B's base is only +0.024 and its
  feature distribution shifted, so expected upside over P14 is small.

Artifacts: `results/uieb_replay_{A,B}_{summary,history}.json`,
`results/uieb_replay_{A,B}_test_pred.npz`, `results/uieb_replay_*_train.log`,
`scripts/finetune_uieb_replay.py`, `scripts/run_uieb_replay_{A,B}.sbatch`.

## Staged backbone unfreeze v2 (2026-12-24, 1352 test)

Backbone-only retrain from `runs/F_nores/best.pt` (1.902M): 30 ep, phase split
3/5/12, LR head/mid/early 1e-4/5e-5/2.5e-5 cosine to 2e-6, EUVP-only anchor
0.2, EUVP val floor gate -0.03, EMA 0.99. Full-res 1352 test:

| Model | PSNR | vs base (paired CI) | coral | UIEB | EUVP | macro | SSIM |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| NORES base | 24.1371 | — | 35.372 | 19.840 | 23.760 | 26.3237 | 0.87191 |
| staged v1 (20 ep) | 24.1533 | +0.0162 [+0.0075,+0.0250] | 35.380 | 19.957 | 23.769 | 26.3686 | 0.87194 |
| **staged v2 backbone** | **24.2131** | **+0.0760 [+0.0402,+0.1127]** | 35.790 | 20.383 | 23.779 | 26.6507 | 0.87211 |
| v2 + frozen P14 heads+TTA+gate | 24.3338 | +0.1967 | 37.363 | 21.168 | 23.760 | 27.4303 | 0.87299 |
| **P14 (final)** | **24.3299** | +0.1928 | 37.530 | 21.118 | 23.749 | 27.4654 | 0.87335 |

- v2 vs v1: +0.0598 [+0.0295,+0.0922]; v2 vs P14: -0.1169 [-0.1735,-0.0602].
- v2 + frozen P14 heads vs P14: +0.0039 [-0.0323,+0.0406] (weighted tie);
  macro -0.0350 -> P14 stays incumbent under the tie-break rule.
- v2 gains are UIEB (+0.543) and coral (+0.418); EUVP +0.020. EUVP floor gate
  fired at ep21-23; selected best ep30 is eligible (`euvp_ok=1`).

Artifacts: `results/backbone_staged/staged2/`, `docs/EXPERIMENTS_AND_FAILURES.md` §11,
`scripts/finetune_backbone_staged.py`, `scripts/run_staged_unfreeze_v2*.sbatch`,
`scripts/run_staged2_p14eval.sbatch`.

## P14-refit-v3: EUVP-perceptual-protected backbone retrain (2026-12-24, 1352 test)

Backbone `F_STAGED3` = `F_STAGED2` fine-tuned 12 ep with EUVP teacher anchor
(NORES; L1 0.6 + LPIPS 0.2) and val EUVP-LPIPS/PNSR floor gate (selected ep8,
val 24.4381, EUVP val LPIPS 0.21571 vs teacher 0.21517). P14 heads/gate refit
on the new backbone; weight 0.8 gate.

| Model | PSNR | vs P14 (paired CI) | coral | UIEB | EUVP | macro | SSIM |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| P14 (incumbent) | 24.3299 | — | 37.530 | 21.118 | 23.749 | 27.4654 | 0.87335 |
| refit-v2 | 24.3635 | +0.0335 [-0.0009,+0.0694] | 37.589 | 21.255 | 23.773 | 27.5393 | 0.87321 |
| **refit-v3** | **24.3642** | **+0.0343 [+0.0075,+0.0632]** | 37.565 | 21.065 | 23.790 | 27.4733 | 0.87370 |
| hybrid (refit-v2 open + P14 closed) | 24.3515 | +0.0216 [-0.0011,+0.0461] | 37.589 | 21.226 | 23.762 | 27.5256 | 0.87351 |

Full 7-metric deltas of refit-v3 vs P14: SSIM +0.00035 (tie), LPIPS +0.00026
(tie; refit-v2 was +0.00134 worse), Edge-PSNR +0.0203 (tie), GradSim 0.00000
(tie), **UIQM -0.00056 and UCIQE -0.00127 (worse)**. Weighted PSNR tie by
|Δ|<=0.05; macro +0.0079. **Accepted (2026-12-24) as the released model**:
strongest single-backbone candidate, LPIPS/SSIM at parity, UIQM/UCIQE slightly
lower; exported to `exports/p14_refit_v3.onnx` (sha256 42fb29e5...4e201,
PyTorch-vs-ONNX maxdiff 8.05e-6 / 2.98e-7). `exports/p14.onnx` is kept for P14.

Hybrid routing (refit-v2 style where its gate opens 165/1352, P14 NORES TTA
otherwise) is the only candidate non-worse on all 7 metrics (6 ties + GradSim
+0.00002 better). It uses two backbones and was not chosen.

Artifacts: `results/p14_refit_v3/` (json/npz/heads/fullmetrics/compare/onnx_validation),
`results/backbone_staged/staged3/`, `results/p14_refit_v2/hybrid_routing.json`.
