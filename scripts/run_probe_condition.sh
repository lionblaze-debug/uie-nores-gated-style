#!/usr/bin/env bash
# Condition-semantics diagnostic probe on frozen NORES (no training).
set -uo pipefail
source /project/liuziang/ARC-Depth/scripts/hpc_env.sh
cd /project/liuziang/ARC-Depth/phys_head

DATA=/project/liuziang/datasets/enhance/enhance_dataset
CKPT=/project/liuziang/ARC-Depth/phys_head/runs/F_nores/best.pt
RES=/project/liuziang/ARC-Depth/phys_head/results_E

echo "[cond] start $(date '+%F %T') host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)"
python probe_condition_semantics.py \
  --data "$DATA" --ckpt "$CKPT" --out "$RES/condition_semantics.json" \
  --crop 256 --batch-size 24 --workers 8 --n-train-euvp 1200 --grad-n 24 --device cuda
rc=$?
echo "[cond] exit=$rc $(date '+%F %T')"
ls -la "$RES/condition_semantics.json" 2>&1
