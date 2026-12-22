#!/usr/bin/env bash
set -uo pipefail
source /project/liuziang/ARC-Depth/scripts/hpc_env.sh
cd /project/liuziang/ARC-Depth/phys_head
DATA=/project/liuziang/datasets/enhance/enhance_dataset
INIT=/project/liuziang/ARC-Depth/phys_head/init/Multi-V7-best.pt
OUT=/project/liuziang/ARC-Depth/phys_head/smoke_F_dcn
rm -rf "$OUT"
echo "[smoke-dcn] $(date '+%F %T') host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)"
python train_enh_gpu.py --data "$DATA" --crop-size 256 --batch-size 48 --epochs 1 --lr 2e-4 \
  --workers 6 --log-every 2 --wide --deep --fdfef --ssm --perceptual --amp \
  --source-weight video=5 --init "$INIT" \
  --finessm --finessm-nores --finessm-dcn \
  --finessm-ch 48 --finessm-grid 16 --finessm-state 16 --finessm-expand 1 \
  --max-steps 4 --output "$OUT"
echo "[smoke-dcn] exit=$? $(date '+%F %T')"
ls -la "$OUT" 2>/dev/null
