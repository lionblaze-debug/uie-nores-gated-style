# UVMulti training-video expansion: 8 -> 16 (job 5320881, 2026-12-23 14:19-16:18, a100x4, 2h00m)

Motivation: causal dropout (job 5313363/5316934) removed the base32 nbr
overfitting collapse but left active ~ zero (no test-time temporal gain). Last
untested lever: more training-video diversity.

Setup: added 8 train videos (video5,24,40,62,84,100,123,137; evenly spaced over
the 62 valid unused train videos in E:/UVMulti) to the original 8
(1,13,22,46,63,82,119,140). New dataset: 22 videos (16 train / 3 val / 3 test),
3520 frames, 3476 triplets (train 2528 / val 474 / test 474). Val/test videos
unchanged. Identical recipe to Stage 1C: base32, 64 ep, crop 256, batch 32,
L1, AdamW lr 2e-4 cosine, 3 seeds 42/43/44, val full-res PSNR selection.
Caches: stage1a cache reused 2240 old rows + computed 1280 new frames
(0.33 s/img); aligned cache written without prev_gt/next_gt (heads center,nbr)
to stay under the 500 GB Lustre quota.

## Main result (test PSNR, 474 frames)

| run | center test | center val | nbr test | nbr val | nbr - center [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stage 1C (8 train videos) | 20.1218 ± 0.4354 | 30.2412 | 19.9192 ± 0.3975 | 29.6301 | -0.2026 [-0.2336,-0.1717] |
| Ext16 (16 train videos) | 19.7938 ± 0.3803 | 25.4466 | 20.0327 ± 0.1994 | 25.9487 | **+0.2389 [+0.1845,+0.2936]** |

Per-seed test (center / nbr / delta):
- s42: 19.2739 / 20.2478 / +0.9739
- s43: 19.9346 / 20.0831 / +0.1486
- s44: 20.1729 / 19.7672 / -0.4057
(mean delta +0.2389, seed-level SD 0.70; 2/3 seeds positive; win rate 63.1%
frames.)

Per-video nbr - center (seed-averaged): video114 +0.630, video23 -0.466,
video7 +0.553.

## Reading

- Adding training videos flips nbr-center from -0.203 to +0.239 (+0.442 dB
  shift), consistent with the overfitting explanation: more video diversity
  lets the neighbour branch generalise better.
- But absolute numbers are not better: nbr 20.033 is still below the 8-video
  center (20.122) and below the dropout nbr models (20.361 / 20.329). Center
  itself drops 20.122 -> 19.794 when trained on 16 videos (val 30.24 -> 25.45),
  i.e. mixing in the new videos helps the nbr delta but hurts the base model on
  the fixed val/test sets; the best absolute test model remains the 8-video
  center / dropout-nbr family, not the 16-video nbr.
- Seed noise remains large (delta +0.97 / +0.15 / -0.41), per-video signs mixed
  (video23 negative). No evidence of a robust, practically useful temporal
  gain over the strong single-frame baseline; oracle remains +3.17 dB.
- Conclusion unchanged: temporal line closed; P14 stays the final model.
- Note: old 14-video aligned cache was deleted to free the Lustre quota; the
  old Stage 1B/1C/2A/diagnosis results are preserved as JSON/NPZ + repo archive.
