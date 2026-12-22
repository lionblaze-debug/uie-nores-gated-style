#!/usr/bin/env bash
# ARM D (HPC A100): perpix-t.  Same recipe as E2c B2 (mixed 10814 pairs,
# 4096 samples/epoch x 40 epochs, crop 256, bs 16, phys head ch32, learned A,
# rec_w 0.1) with --phys-perpix: the per-image scalar logit path is removed,
# t is a pure spatial map pinned near identity with a non-saturated bias
# (sigmoid(4.0) -> t~0.98, 7x larger gradient than the old sigmoid(6.0) cap),
# and the global context enters the spatial branch through a pooled feature.
#
# Why: on E2c/C the learned t was t_R ~ 0.57 (within-image std 0.14) but
# t_G = t_B = 1.000 exactly, while the paired oracle fit says UIEB needs
# t ~ (0.57, 0.74, 0.73).  G/B were stuck at the t_hi boundary.
set -uo pipefail
source /project/liuziang/ARC-Depth/scripts/hpc_env.sh
cd /project/liuziang/ARC-Depth/phys_head
DATA=/project/liuziang/datasets/enhance/enhance_dataset
OUT=/project/liuziang/ARC-Depth/phys_head/runs/D_perpix
mkdir -p "$OUT"
echo "[D] start $(date '+%F %T')  host=$(hostname)  gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)"
python train_enh_gpu.py \
  --data "$DATA" --crop-size 256 --batch-size 16 \
  --samples-per-epoch 4096 --epochs 40 --lr 2e-4 --workers 8 --log-every 64 \
  --wide --deep --fdfef --ssm \
  --phys-head --phys-ch 32 --phys-a-learn --phys-perpix \
  --phys-rec-weight 0.1 --phys-tv-weight 0.02 \
  --resume --output "$OUT"
echo "[D] done $(date '+%F %T')"
