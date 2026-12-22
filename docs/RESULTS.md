# Results

## Protocol

- 1,352 full-resolution test pairs: coral 74, UIEB 89, EUVP 1,189
  (dark 552 / in 369 / sc 217 / test 51); output padded to multiple of 16 and
  cropped back; clamp [0, 1].
- "Official weighted" PSNR weights the group means by 74 / 89 / 1189
  (EUVP dominates at 88%). "Pooled" is the plain mean over the 1,352 pairs.
- Significance: paired stratified bootstrap, 20,000 resamples.
- Metrics: PSNR, SSIM, LPIPS (AlexNet), Edge-PSNR, GradSim, UIQM, UCIQE.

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

## Same-data FUSION control (pending at snapshot)

FUSION (CVPRW 2025, 0.28M) was retrained from scratch on our 10,814 train pairs
with the NORES recipe (`configs/fusion_ours_run_config.json`). Job submitted
2026-12-22 morning; at snapshot time (09:35) it was at epoch 7/40. Results will
be `results/FUSION_OURS__full.json` when the run finishes.
