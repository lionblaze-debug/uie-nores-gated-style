#!/usr/bin/env bash
# Step 0: linear probe of frozen NORES U/stem features -> per-cell colour
# degradation statistics (12-d), plus offline reference numbers printed.
set -uo pipefail
source /project/liuziang/ARC-Depth/scripts/hpc_env.sh
cd /project/liuziang/ARC-Depth/phys_head

DATA=/project/liuziang/datasets/enhance/enhance_dataset
CKPT=/project/liuziang/ARC-Depth/phys_head/runs/F_nores/best.pt
OUT=/project/liuziang/ARC-Depth/phys_head/results_E/probe_u_colorstats.json

echo "[probe0] start $(date '+%F %T') host=$(hostname)"
python probe_u_colorstats.py --data "$DATA" --ckpt "$CKPT" --out "$OUT" \
  --max-train 1024 --max-val 512 --epochs 12 --batch-size 16 --workers 8 --device cuda
echo "[probe0] exit=$? $(date '+%F %T')"
