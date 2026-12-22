#!/usr/bin/env bash
# E-arm rerun after fixing the --samples-per-epoch bug (it used to take the
# first N sorted files = euvp_dark only).
#
# Usage: bash run_E_fixed.sh A   -> baseline, L5 recipe
#        bash run_E_fixed.sh D   -> L5 recipe + perpix physical head
#
# L5 recipe restored in full:
#   full 10814 pairs per epoch (no sample cap), batch 48, 30 epochs,
#   --perceptual (VGG16), --amp, --source-weight video=5 (coral 5x),
#   warm start from Multi-V7 (same as L5), lr 2e-4.
set -uo pipefail
ARM="${1:?usage: run_E_fixed.sh A|D}"
source /project/liuziang/ARC-Depth/scripts/hpc_env.sh
cd /project/liuziang/ARC-Depth/phys_head

DATA=/project/liuziang/datasets/enhance/enhance_dataset
INIT=/project/liuziang/ARC-Depth/phys_head/init/Multi-V7-best.pt

COMMON="--data $DATA --crop-size 256 --batch-size 48 --epochs 30 --lr 2e-4 \
--workers 8 --log-every 40 --wide --deep --fdfef --ssm \
--perceptual --amp --source-weight video=5 --init $INIT --resume"

if [ "$ARM" = "A" ]; then
  OUT=/project/liuziang/ARC-Depth/phys_head/runs/E_A
  mkdir -p "$OUT"
  echo "[E-A] start $(date '+%F %T') host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)"
  python train_enh_gpu.py $COMMON --output "$OUT"
  echo "[E-A] done $(date '+%F %T')"
elif [ "$ARM" = "D" ]; then
  OUT=/project/liuziang/ARC-Depth/phys_head/runs/E_D
  mkdir -p "$OUT"
  echo "[E-D] start $(date '+%F %T') host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)"
  python train_enh_gpu.py $COMMON \
    --phys-head --phys-ch 32 --phys-a-learn --phys-perpix \
    --phys-rec-weight 0.1 --phys-tv-weight 0.02 \
    --output "$OUT"
  echo "[E-D] done $(date '+%F %T')"
else
  echo "unknown arm $ARM" >&2
  exit 2
fi
