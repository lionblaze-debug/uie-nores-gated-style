# Checkpoints

These weights are copied from the HPC project `phys_head` and are **not tracked
in git** (large binary files). They are required to reproduce P14 inference.
SHA-256 prefixes below; full hashes can be regenerated with `sha256sum`.

| File | Size (MB) | SHA-256 (prefix) | Content |
| --- | ---: | --- | --- |
| `nores_best.pt` | 23.03 | `367de3d8c416b05c` | NORES backbone (`RGBEnhancerV7`), 30 epochs |
| `d3v2_nores_heads.pt` | 1.85 | `394ad395f4800d8e` | D3v2 heads; contains `xm`/`xs` standardizer and `mlp42` |
| `d3v2_nores_s123_heads.pt` | 1.85 | `8c2aa9601342a05c` | seed-123 head; P14 `mlp123` member |
| `d4_nores_extra_heads.pt` | 3.60 | `002433734daad51e` | `wide` head and `pca` basis |
| `d5_nores_heads.pt` | 1.70 | `93e8c2351115b449` | MSE-trained head; P14 `mse` member |
| `p9_protect_heads.pt` | 3.34 | `0abb49caeca31743` | protected head (`neg`); P14 `neg` member |
| `gate_clf_ens.pt` | 4.16 | `339860da7c6d4e4b` | 5-seed domain classifier ensemble (3-class) |
| `fusion_ours_best.pt` | 3.57 | `b1b314f31922bd49` | FUSION same-data control (final best, epoch 36) |

Remote origins:

- `nores_best.pt`: `runs/F_nores/best.pt`
- other heads: `results_E/*_heads.pt`
- domain classifier: `results_E/gate_clf_ens.pt`
- FUSION: `runs/F_FUSION_OURS/best.pt`
