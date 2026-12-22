# Scripts

All Python modules are kept flat so the archive can run with `scripts/` as the
import root (the original scripts add their own directory to `sys.path`).

## Core

| File | Role |
| --- | --- |
| `dataset_enhance.py` | paired enhancement dataset (crop/augment, source tags) |
| `train_rgb_v7.py` | `RGBEnhancerV7` backbone (FDFEF, FineSSM, SimpleSSM), training utils |
| `train_enh_gpu.py` | full training entry point (NORES etc.), losses, progress |
| `xbench.py` | model loading and evaluation helpers (`prepare`, `pad_to`, metrics) |
| `test_crop_compare_full.py` | 7 metric implementations used by the protocol |
| `probe_gated_style.py` | feature extraction (`features_and_y0`), `GatedStyleHead`, `apply_style` |
| `probe_gated_style_full2.py` | D3-full domain gate / classifier |
| `probe_style_extra.py` | D4 reliability + `LowRankStyleHead` (PCA) |
| `probe_style_v2.py`, `probe_style_v3.py` | D5/D6 ensembling and head variants |
| `probe_style_protect.py` | P9 protected head (`neg`) |
| `probe_style_combo.py` | P10 combined head selection (`neg_repl42`) |
| `probe_tta_style.py` | P11/P14 TTA + style evaluation |
| `probe_p14_fullmetrics.py` | P14 7-metric evaluation |
| `probe_gate_val.py` | validation-only gate calibration (tau sweep) |
| `probe_metric_full.py` | full-metric evaluation used by D7/D8 |
| `diag_stagea_main.py`, `analyze_stagea.py` | Stage A residual/spectrum diagnostics |
| `stagea2_global_head.py` | Stage A2 global affine head screen (failed) |
| `finetune_base_psnr.py` | P12 PSNR fine-tune |
| `joint_style_decoder.py` | P13 joint decoder + style fine-tune (failed) |
| `finetune_fdfef_bands.py`, `finetune_fdfef_bands_iso.py` | 3-band FDFEF arms (failed) |
| `measure_band_drift.py` | band gate drift analysis |
| `finetune_freq_loss.py` | multi-scale FFT L1 arm (failed) |
| `probe_bottleneck_fft.py` | zero-init bottleneck FFT branch arm (failed) |
| `eval_external_sandbar.py` | SandBAR external evaluation + leakage audit input |
| `train_fusion_ours.py`, `eval_fusion_ours.py`, `fusion_src/` | same-data FUSION control |

`sources` with prefix `probe_*`, `diag_*`, `diagnose_*` are analysis scripts;
`*.sbatch` / `*.sh` are the original Slurm/HPC launch scripts (paths refer to
`/project/liuziang/ARC-Depth/phys_head` and the HPC dataset path; adjust before
rerunning).
