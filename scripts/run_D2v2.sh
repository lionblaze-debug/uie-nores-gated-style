#!/usr/bin/env bash
# D2-v2: bounded residual-affine head probes trained with image-space loss
set -uo pipefail
source /project/liuziang/ARC-Depth/scripts/hpc_env.sh
cd /project/liuziang/ARC-Depth/phys_head
DATA=/project/liuziang/datasets/enhance/enhance_dataset
CKPT=/project/liuziang/ARC-Depth/phys_head/runs/F_nores/best.pt
RES=/project/liuziang/ARC-Depth/phys_head/results_E
echo "[d2v2] start $(date '+%F %T') host=$(hostname)"
python probe_affine_head.py --data "$DATA" --ckpt "$CKPT" --out "$RES/affine_head.json" \
  --crop 256 --batch-size 24 --workers 8 --n-train-euvp 1600 --epochs 40 \
  --train-batch 32 --lr 1e-3 --device cuda
rc=$?
echo "[d2v2] exit=$rc $(date '+%F %T')"
ls -la "$RES/affine_head.json" 2>&1
