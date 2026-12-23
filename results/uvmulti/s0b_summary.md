# S0b: second-chance temporal-prior probe + existing NORES degradation head (job 5327912, 2026-12-23 18:34–19:00, gpu V100, 26m13s, exit 0)

Question (user): give the temporal-degradation-prior idea another chance and/or
combine it with the existing NORES degradation head (`U`).

## Setup

- Data: 48 train videos + 3 val (video4/55/108) + 3 test (video7/23/114)
  = 54 videos × 160 frames = 8640 frames at 192×320. The 32 extra train
  videos were added by streaming from a tar on HPC (Lustre `/project` inode
  quota 492.8k/500k prevented extracting 10k files):
  video6,9,10,15,19,25,31,37,38,42,44,50,53,60,66,70,76,81,83,86,91,92,96,
  101,107,118,122,124,127,129,131,136.
- Targets (13 per-frame): psnr_raw_enh, res_luma_rms, luma_gain_log,
  contrast_log, op_rg_shift, op_yb_shift, sat_log, grad_log, dark_diff,
  res_r/g/b_mean, and temporal_instability recomputed for all 54 videos at
  96×160 with Farneback flow + forward-backward consistency mask (online,
  no full-res aligned cache).
- Features (frozen, ridge probe with val-selected alpha, test = held-out videos):
  - `color_stats` (26-d hand-crafted colour/gradient stats);
  - `U` = existing NORES degradation head (`deg_stem → deg_ssm → deg_norm`,
    48-ch feature map mean+std pool = 96-d), frozen `F_nores/best.pt`;
  - encoders: 0.9M CNN (width 32), adjacent-frame InfoNCE (`enc_time`,
    seeds 42/43/44), far-frame InfoNCE control (`enc_shuf`, |Δt|≥40, same
    3 seeds), random init (`enc_rand`), supervised 12-attr reference
    (`enc_sup`, seeds 42/43); 30 epochs × 40 steps × batch 64 pairs;
  - combinations: U+color, U+color+time, U+color+shuf, U+time, color+time.

## Main results (test R², held-out videos; well8 = 8 well-conditioned attrs)

| method | macro12 test | macro12 val | well8 test | well8 val | well8 Spearman | instab R² | instab ρ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| color_stats | 0.161 | 0.726 | **0.841** | 0.737 | **0.954** | −0.337 | 0.128 |
| U_deghead (frozen NORES deg head) | −0.023 | 0.660 | 0.553 | 0.681 | 0.896 | −0.784 | −0.318 |
| U+color | 0.133 | 0.710 | 0.625 | 0.752 | 0.888 | −1.971 | −0.048 |
| enc_rand | −0.210 | 0.392 | 0.592 | 0.464 | 0.877 | −4.407 | 0.333 |
| enc_shuf_mean (far-frame) | **0.266** | 0.729 | 0.795 | 0.706 | 0.882 | −2.445 | 0.118 |
| enc_time_mean (adjacent-frame) | **−1.055** | 0.424 | **0.057** | 0.460 | 0.794 | −4.153 | 0.606 |
| color+time_mean | −0.252 | 0.620 | 0.529 | 0.697 | 0.901 | −0.990 | 0.379 |
| U+color+time_mean | 0.162 | 0.669 | 0.660 | 0.737 | 0.857 | −2.131 | 0.238 |
| U+color+shuf_mean | **0.517** | **0.896** | **0.842** | **0.914** | 0.916 | −0.141 | −0.170 |
| U+time_mean | −0.071 | 0.615 | 0.516 | 0.660 | 0.812 | −0.626 | 0.185 |
| enc_sup_mean | 0.366 | 0.715 | 0.764 | 0.725 | 0.904 | −0.289 | −0.196 |

Gates: `temporal_adds_over_deghead` = +0.0357 (threshold 0.05) → FAIL;
`time_minus_color` = −0.785, `time_minus_shuf` = −0.738 → FAIL;
`instab_predictable`: best ρ 0.676 (enc_time_s44) ≥ 0.30 → **flagged true
(see caveats below)**. `any_positive` therefore true only via the instability
rank flag.

## Why the single positive flag is not evidence of a temporal prior

- `temporal_instability` scale shifts across splits (train std 0.0050, val
  0.0026, test 0.0012; test per-video means 0.0049/0.0026/0.0041). All
  models over/under-shoot test scale → R² is strongly negative (time −4.15,
  color −0.34). Spearman is rank-only and on test is dominated by ranking the
  3 videos by their mean instability.
- Within-video, enc_time_mean R² is −3.34 (within-rank ρ 0.24 / −0.25 / 0.46
  for video114/23/7), while simple color_stats already get within-video R²
  +0.41 and within-video ρ 0.42 / 0.35 / 0.44; on val, color_stats R² 0.77
  vs enc_time 0.49. So instability is not specifically temporal; single-frame
  color predicts it at least as well.

## Combining with the degradation head

- U alone (0.553 well8) is below color stats (0.841); U has real signal
  (within-video R² 0.490 vs color 0.639) but is weaker.
- U+color is worse than color alone (0.625 vs 0.841, within-video 0.286 vs
  0.639) — the 96-d frozen U features overfit the 48 training videos in a
  ridge probe.
- Temporal adjacency adds +0.036 over U+color (0.660 vs 0.625, below the
  0.05 gate); U+color+time val 0.737 < U+color 0.752, within-video R² 0.234
  < 0.286. No incremental value.
- Far-frame control (`enc_shuf`) is the only strong self-supervised feature
  (0.795 well8); U+color+shuf reaches well8 0.842, statistically tied with
  color stats (+0.001, frame-bootstrap CI [−0.005,+0.007]) and within-video
  R² 0.534 < color 0.639. Its macro12 gain (0.161→0.517, val 0.896) comes from
  ill-conditioned targets (contrast_log 0.72 vs 0.34, res_luma_rms 0.75 vs
  −1.22) and is not robust. Far-frame same-video InfoNCE learns a video-level
  "water/scene appearance style" rather than frame-to-frame dynamics.

## Verdict

- S0b still gives no evidence that adjacent-frame temporal self-supervision
  produces a generalisable single-frame degradation prior that improves on
  colour statistics, and combining with the existing NORES degradation head
  does not rescue it (U+color+time ≈ U+color, below color alone).
- Caveats: 54 videos / 6 held-out videos, ridge probes on frozen features,
  small 0.9M encoder; test target scale shifts make R² unforgiving, so rank
  and within-video metrics were reported. If revisited, the only remaining
  honest option is end-to-end training with physical targets (depth/flow/
  attenuation) and much larger video data — not a frozen-feature probe.
- Decision: S0/S0b line closed; S1 distillation not started; P14 remains the
  final model.
