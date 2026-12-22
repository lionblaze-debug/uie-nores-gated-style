# Data Layout

The dataset is not redistributed in this repository. Expected layout passed to
`--data`:

```text
enhance_dataset/
  train/input/<name>   train/target/<name>    10814 pairs
  val/input/<name>     val/target/<name>        1352 pairs
  test/input/<name>    test/target/<name>       1352 pairs
```

File-name prefixes define groups (see `scripts/test_crop_compare_full.py`):

| Prefix | Group | Test n | Official weight |
| --- | --- | ---: | ---: |
| `video` | coral | 74 | 74 |
| `uieb` | UIEB | 89 | 89 |
| `euvp_dark` | EUVP | 552 | 1189 (all EUVP) |
| `euvp_in` | EUVP | 369 | |
| `euvp_sc` | EUVP | 217 | |
| `euvp_test` | EUVP | 51 | |

Training-set composition: video/coral 587, UIEB 712, EUVP 9515 (dark 4414,
in 2953, sc 1736, test 412). Sampling used `source_weight="video=5"` (each
video sample weighted 5x in the WeightedRandomSampler, effective share ~21%).

The validation split follows the same prefix scheme: coral 73, UIEB 89,
EUVP 1190. Earlier model-selection runs also used a fixed 130-image subset
(coral 30 / UIEB 40 / EUVP 60).

## Leakage Note

The test pool overlaps public training splits used by external UIE models
(UIEB: 80/89 test images appear in SandBAR's train list; EUVP: 206/1189).
Our own internal train/val/test splits are disjoint from each other, but any
comparison against external weights must first remove these overlaps.
