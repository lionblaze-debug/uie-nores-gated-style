#!/usr/bin/env bash
# D3: confidence-gated per-image style head on frozen NORES / DCNRES features.
#   usage: bash run_D3.sh nores|dcnres            (full run, crop-256 test + full-image test)
#          D3_EXTRA="--limit-train 300 --epochs 4 --warmup 2 --skip-full --full-max 20" bash run_D3.sh nores  (smoke)
set -uo pipefail
source /project/liuziang/ARC-Depth/scripts/hpc_env.sh
cd /project/liuziang/ARC-Depth/phys_head

TAG="${1:-nores}"
case "$TAG" in
  nores)  CKPT=/project/liuziang/ARC-Depth/phys_head/runs/F_nores/best.pt ;;
  dcnres) CKPT=/project/liuziang/ARC-Depth/phys_head/runs/F_DCNRES_l2_005/best.pt ;;
  *) echo "unknown tag: $TAG"; exit 2 ;;
esac
DATA=/project/liuziang/datasets/enhance/enhance_dataset
RES=/project/liuziang/ARC-Depth/phys_head/results_E
EXTRA="${D3_EXTRA:-}"

echo "[D3_${TAG}] start $(date '+%F %T') host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
python probe_gated_style.py \
  --data "$DATA" --ckpt "$CKPT" --tag "$TAG" \
  --out "$RES/gated_style_${TAG}.json" \
  --npz "$RES/gated_style_${TAG}_per_image.npz" \
  --crop 256 --batch-size 16 --workers 8 --n-train-euvp 1600 \
  --epochs 40 --warmup 15 --train-batch 32 --lr 1e-3 --gate-reg 0.001 \
  --seed 42 --device cuda $EXTRA
rc=$?
echo "[D3_${TAG}] exit=$rc $(date '+%F %T')"
ls -la "$RES/gated_style_${TAG}.json" "$RES/gated_style_${TAG}_per_image.npz" 2>&1
