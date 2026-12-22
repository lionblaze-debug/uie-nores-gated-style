#!/usr/bin/env bash
# D3-full: gated style head trained/evaluated on the full-image protocol.
#   usage: bash run_D3_full.sh nores|dcnres
#          D3_EXTRA="--limit-train 80 --test-per-group 10 --epochs 4 --warmup 2" bash run_D3_full.sh nores  (smoke)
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

echo "[D3FULL_${TAG}] start $(date '+%F %T') host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
python probe_gated_style_full.py \
  --data "$DATA" --ckpt "$CKPT" --tag "full_${TAG}" \
  --out "$RES/gated_style_full_${TAG}.json" \
  --npz "$RES/gated_style_full_${TAG}_per_image.npz" \
  --save-heads "$RES/gated_style_full_${TAG}_heads.pt" \
  --crop 256 --n-train-euvp 1600 --epochs 40 --warmup 15 \
  --train-batch 32 --lr 1e-3 --gate-reg 0.001 --seed 42 --device cuda $EXTRA
rc=$?
echo "[D3FULL_${TAG}] exit=$rc $(date '+%F %T')"
ls -la "$RES/gated_style_full_${TAG}.json" "$RES/gated_style_full_${TAG}_per_image.npz" 2>&1
