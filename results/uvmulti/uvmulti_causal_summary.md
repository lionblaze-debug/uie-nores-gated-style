# UVMulti causal neighbor-dropout test (job 5313363, 2026-12-23 10:23–12:06, a100x4, 1h43m)

Hypothesis: the base32/64ep nbr branch overfits the 8 training videos (relies on
neighbour pixel appearance rather than generalizable cues); if so, training with
per-sample neighbour-channel dropout (zero channels 6:14 with prob p) should
restore generalization.

Setup: base32/64ep, 3 seeds 42/43/44, same cache/recipe as Stage 1C; arms
nbr_drop0.5 and nbr_drop0.75 (head nbr only). Reference (Stage 1C, same seeds):
center 20.1218 ± 0.4354 (val 30.2412), nbr 19.9192 ± 0.3975 (val 29.6301).

## Main results (test PSNR, 474 frames)

| model | test mean ± std | val mean | vs 1C center (frame-bootstrap) | vs 1C nbr |
| --- | ---: | ---: | ---: | ---: |
| Stage 1C nbr | 19.9192 ± 0.3975 | 29.6301 | −0.2026 [−0.2336,−0.1717] | — |
| nbr drop p=0.50 | **20.3609 ± 0.4533** | 29.2641 | **+0.2391 [+0.2102,+0.2672]**, win 90.3% | +0.4417 [+0.4281,+0.4550] |
| nbr drop p=0.75 | **20.3287 ± 0.2539** | 29.0045 | **+0.2069 [+0.1859,+0.2278]**, win 82.9% | +0.4095 [+0.3810,+0.4368] |

Seed-averaged per-video delta vs Stage 1C center: drop50 video114 +0.134 /
video23 +0.233 / video7 +0.350; drop75 +0.133 / +0.261 / +0.227
(all three test videos positive; Stage 1C nbr was negative on all three).

## Per-seed (large seed variance)

| seed | 1C center | 1C nbr | drop50 | drop50 − center | drop75 | drop75 − center |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 20.2280 | 19.7029 | 20.7862 | +0.5582 | 19.9938 | −0.2342 |
| 43 | 19.5434 | 19.5780 | 20.5637 | +1.0203 | 20.6083 | +1.0649 |
| 44 | 20.5940 | 20.4767 | 19.7327 | −0.8613 | 20.3840 | −0.2100 |
| mean | 20.1218 | 19.9192 | 20.3609 | **+0.2391** | 20.3287 | **+0.2069** |
| seed-level diff SD | | | | 0.98 | | 0.74 |

Caveat: the frame-level bootstrap CI treats the 3-seed average as fixed and does
not include seed variance; with only 3 seeds, the seed-level differences are
not significant (drop50 2/3 seeds positive, drop75 1/3 positive). Dropout
recovers the nbr mean to (slightly above) the center level and eliminates the
all-video deficit, but the effect (+0.21–0.24 dB) is within seed noise. Val PSNR
is lower than center (29.26 / 29.00 vs 30.24) while test is higher, so the
val/test gap shrinks (center 10.12 dB, nbr 9.71, drop50 8.90, drop75 8.68).

## Conclusion (pending neighbour-ablation diagnostics, job 5316934)

Directionally consistent with the overfitting hypothesis: neighbour-channel
dropout turns the base32 nbr deficit (−0.203) into a small positive gain
(+0.21–0.24 over center, +0.41–0.44 over no-dropout nbr) with all test videos
positive on the seed average. Evidence is not yet conclusive at n=3 seeds; next
levers would be more seeds (6–8) and/or expanding training videos from 8 to
16–24.
