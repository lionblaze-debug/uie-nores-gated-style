#!/usr/bin/env bash
# D2-v2 on CPU partition (hpib): bounded residual-affine head probes
set -uo pipefail
source /project/liuziang/ARC-Depth/scripts/hpc_env.sh
cd /project/liuziang/ARC-Depth/phys_head
DATA=/project/liuziang/datasets/enhance/enhance_dataset
CKPT=/project/liuziang/ARC-Depth/phys_head/runs/F_nores/best.pt
RES=/project/liuziang/ARC-Depth/phys_head/results_E
echo "[d2v2cpu] start $(date '+%F %T') host=$(hostname) cpus=$(nproc)"
python probe_affine_head.py --data "$DATA" --ckpt "$CKPT" --out "$RES/affine_head_cpu.json" \
  --crop 256 --batch-size 16 --workers 8 --n-train-euvp 1200 --epochs 30 \
  --train-batch 32 --lr 1e-3 --device cpu
rc=$?
echo "[d2v2cpu] exit=$rc $(date '+%F %T')"
ls -la "$RES/affine_head_cpu.json" 2>&1
