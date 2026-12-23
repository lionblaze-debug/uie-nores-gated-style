# S0 feasibility diagnostic — temporal self-supervised degradation probe (job 5326423, 2026-12-23 17:23–17:38, gpu V100, 14m47s)

Question: can a single-frame-usable degradation representation be learned from
temporal self-supervision (adjacent raw frames, InfoNCE) and beat hand-crafted
single-frame colour/gradient statistics? Pre-registered gate: time − color ≥
0.10 macro R² AND time − shuf ≥ 0.05 AND color+time − color ≥ 0.05 AND
supervised reference macro R² ≥ 0.50.

Data: 22 UVMulti videos (16 train / 3 val / 3 test) x 160 frames at 192x320.
Targets (13): psnr_raw_enh, res_luma_rms, luma_gain_log, contrast_log,
op_rg_shift, op_yb_shift, sat_log, grad_log, dark_diff, res_r/g/b_mean,
temporal_instability (masked luma neighbour diff from aligned cache).
Encoders: 0.9M CNN (width 32), time-InfoNCE / far-frame InfoNCE (shuf) 3 seeds
each, random init, supervised (12 static attrs, 2 seeds); frozen features ->
ridge probe (val-selected alpha), test = held-out videos.

## Gate result: FAIL

| method | macro R² (12 static, test) | macro R² (val) | well-conditioned 8 attrs (test) | temporal_instability R² |
| --- | ---: | ---: | ---: | ---: |
| color_stats (26-d) | **0.323** | 0.604 | **0.836** | −0.275 |
| enc_rand | −0.601 | 0.373 | 0.412 | −4.237 |
| enc_shuf_mean (far frames) | −0.391 | 0.478 | 0.699 | −7.687 |
| enc_time_mean (adjacent) | **−1.025** | −0.050 | 0.540 | −7.659 |
| color + enc_time | −0.354 | 0.674 | 0.641 | −5.554 |
| enc_sup_mean (label ref) | 0.028 | 0.324 | 0.703 | −5.704 |

- time − color = −1.348; time − shuf = −0.634; color+time − color = −0.677;
  sup macro R² = 0.028 < 0.50. Gate passes none of its four criteria.
- Per-attribute: the 12-target macro is dominated by ill-conditioned targets
  with tiny variance (res_b_mean std 0.024, grad_log etc.), giving large
  negative R² for every model; on the 8 well-conditioned targets colour stats
  already reach 0.84 test R² (psnr 0.94, op shifts 0.90/0.87, sat 0.90,
  dark_diff 0.97, res_r 0.94); enc_time is lower on almost every one
  (psnr 0.84, op_rg 0.77, dark_diff 0.92, res_r 0.87) and worse than the
  far-frame control (0.699) overall.
- Temporal encoder training itself worked: InfoNCE loss 1.0 (adjacent) vs 2.2
  (far-frame), i.e. it learned strong temporal-proximity features, but these
  features do not linearly predict degradation attributes better than simple
  colour statistics.
- temporal_instability (sequence-derived scalar, std 0.002) is not predictable
  from single-frame features by any encoder (R² < 0; MAE 0.003–0.004 vs std
  0.002), so it cannot serve as a single-frame prior.
- Supervised reference also only reaches 0.70 on the well-conditioned targets
  (macro 0.028 due to ill-conditioned targets), i.e. with 16 training videos
  the attribute task itself is weakly learnable on held-out domains.

## Verdict

S0 fails its pre-registered gate: no evidence that temporal self-supervision
yields a single-frame-usable degradation prior beyond hand-crafted colour
statistics, and the sequence-derived temporal-instability target is not
single-frame predictable. Per the gate, S1 (sequence -> single-frame
distillation / auxiliary-head training) is stopped; P14 remains the final model.
Caveats if revisited: only 16 training videos + linear probes + one small CNN;
a revised S0 would need the full 70-video train set (requires freeing Lustre
quota), per-video-normalised targets / rank metrics, and explicit physical
targets (depth/flow/attenuation) rather than enhancement-residual statistics.
