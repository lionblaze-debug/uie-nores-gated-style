#!/usr/bin/env bash
# Arm C (HPC): same recipe as E2c arm B on the 4090D (mixed 10814 pairs,
# 4096 samples/epoch x 40 epochs, crop 256, bs 16, phys head ch32, learned A),
# with ONE change: reconstruction weight lambda_rec 0.1 -> 0.5.
#
# Rationale: on E2c the reconstruction residual was |rec-I|/|J-I| = 0.32,
# i.e. the "physics" was only loosely enforced.  Baseline to beat (same budget,
# trained on 4090D):  A2 pooled 21.152 / uieb 17.622 / euvp 21.282 / coral 23.304
#                      B2 pooled 21.227 / uieb 17.839 (+0.216) ...
set -uo pipefail
source /project/liuziang/ARC-Depth/scripts/hpc_env.sh
cd /project/liuziang/ARC-Depth/phys_head
DATA=/project/liuziang/datasets/enhance/enhance_dataset
OUT=/project/liuziang/ARC-Depth/phys_head/runs/C_rec05
mkdir -p "$OUT"
echo "[C] start $(date '+%F %T')  host=$(hostname)  gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)"
python train_enh_gpu.py \
  --data "$DATA" --crop-size 256 --batch-size 16 \
  --samples-per-epoch 4096 --epochs 40 --lr 2e-4 --workers 8 --log-every 64 \
  --wide --deep --fdfef --ssm \
  --phys-head --phys-ch 32 --phys-a-learn \
  --phys-rec-weight 0.5 --phys-tv-weight 0.02 \
  --resume --output "$OUT"
echo "[C] done $(date '+%F %T')"
