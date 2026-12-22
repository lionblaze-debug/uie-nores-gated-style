# Provenance

- Source project: `/project/liuziang/ARC-Depth/phys_head` (HPC) and local
  `D:/RDK/experiments/scripts`, `D:/RDK/data/video131` (enhancement files only).
- Task line: underwater image enhancement (NORES + gated residual style head,
  D3-D8, P9-P14, Stage A/A2, FDFEF band/FFT ablations, external SandBAR audit).
- Local snapshot date: 2026-12-22 (FETCHED from remote bundle `_repo_bundle.tgz`,
  322 files, 54 MB before curation).
- Dataset: `enhance_dataset` (train 10814 / val 1352 / test 1352 pairs) is NOT
  bundled. It is derived from the local `data/video131/enhance_dataset`
  (source prefixes: `video`, `uieb`, `euvp_dark`, `euvp_in`, `euvp_sc`,
  `euvp_test`). Training set composition: video 587, UIEB 712, EUVP 9515.
  Test composition: coral 74, UIEB 89, EUVP 1189 (dark 552 / in 369 / sc 217 /
  test 51).
- Excluded from the repository: `data/video131` (depth/segmentation/multi-task
  code and all image data), large raw feature caches
  (`results_E/d3_cache_nores.pt`, 15.6 GB; `d3v2_smoke_cache.pt`, 527 MB),
  full training-run checkpoint trees under `runs/` except the two final best
  checkpoints and archived configs, legacy physics-stage scripts not used by
  the enhancement line, and the external SandBAR repository checkout.
- External code: `scripts/fusion_src/` is the FUSION (CVPRW 2025,
  `shravan-18/FUSION`) model code with a minimal CBAM `C=1` fix
  (`max(1, gate_channels // reduction_ratio)`); it is used only for the
  same-data control experiment.
- Checkpoints in `checkpoints/` are copied from the remote phys_head and are
  git-ignored; hashes are recorded in `checkpoints/README.md`.
- Result files in `results/` are the union of remote `results_E/` and local
  `experiments/results/phys/` (JSON/NPZ only, small files); `results/logs/`
  contains the Slurm logs copied from the remote project root.

`SOURCE_MANIFEST.sha256` records hashes for bundled source, scripts, configs,
docs, and result files.
