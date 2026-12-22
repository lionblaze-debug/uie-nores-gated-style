#!/usr/bin/env bash
# D1 (data audit for target-style ambiguity) + D2 (nonlinear affine ceiling probe)
set -uo pipefail
source /project/liuziang/ARC-Depth/scripts/hpc_env.sh
cd /project/liuziang/ARC-Depth/phys_head

DATA=/project/liuziang/datasets/enhance/enhance_dataset
CKPT=/project/liuziang/ARC-Depth/phys_head/runs/F_nores/best.pt
RES=/project/liuziang/ARC-Depth/phys_head/results_E

echo "[d1d2] start $(date '+%F %T') host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)"
python audit_style_ambiguity.py --data "$DATA" --out "$RES/style_audit_train.json" \
  --split train --crop 256 --batch-size 32 --workers 8 --device cuda --near-topk 300
rc1=$?
echo "[d1d2] D1 exit=$rc1 $(date '+%F %T')"
python probe_affine_ceiling.py --data "$DATA" --ckpt "$CKPT" --out "$RES/affine_ceiling.json" \
  --crop 256 --batch-size 24 --workers 8 --n-train-euvp 1600 --eval-split test --device cuda
rc2=$?
echo "[d1d2] D2 exit=$rc2 $(date '+%F %T')"
ls -la "$RES/style_audit_train.json" "$RES/affine_ceiling.json" 2>&1
