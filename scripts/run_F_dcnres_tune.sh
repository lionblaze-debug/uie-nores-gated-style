#!/usr/bin/env bash
# Step 1 follow-up: short tuning / reproduction arms for the frozen-NORES
# deformable-conv residual adapter (P0-B, --finessm-dcnres).
#   usage: bash run_F_dcnres_tune.sh l2_005 | l2_05 | seed123
set -uo pipefail
source /project/liuziang/ARC-Depth/scripts/hpc_env.sh
cd /project/liuziang/ARC-Depth/phys_head

ARM="${1:-}"
case "$ARM" in
  l2_005)  EXTRA="--finessm-dcnres-l2 0.005"; TAG="EBASE-DCNRES-L005" ;;
  l2_05)   EXTRA="--finessm-dcnres-l2 0.05";  TAG="EBASE-DCNRES-L050" ;;
  seed123) EXTRA="--finessm-dcnres-l2 0.02 --seed 123"; TAG="EBASE-DCNRES-S123" ;;
  *) echo "unknown arm: $ARM"; exit 2 ;;
esac
LOW="${ARM}"

DATA=/project/liuziang/datasets/enhance/enhance_dataset
INIT=/project/liuziang/ARC-Depth/phys_head/runs/F_nores/best.pt
OUT=/project/liuziang/ARC-Depth/phys_head/runs/F_DCNRES_${ARM}
RES=/project/liuziang/ARC-Depth/phys_head/results_E
mkdir -p "$OUT" "$RES"

COMMON="--data $DATA --crop-size 256 --batch-size 48 --epochs 5 --lr 1e-3 \
--workers 8 --log-every 40 --wide --deep --fdfef --ssm \
--perceptual --amp --source-weight video=5 --init $INIT --resume"

echo "[F_DCNRES_${ARM}] start $(date '+%F %T') host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)"
python train_enh_gpu.py $COMMON \
  --finessm --finessm-nores --finessm-dcnres $EXTRA \
  --finessm-ch 48 --finessm-grid 16 --finessm-state 16 --finessm-expand 1 \
  --output "$OUT"
rc=$?
echo "[F_DCNRES_${ARM}] train exit=$rc $(date '+%F %T')"
if [ "$rc" = "0" ] && [ -f "$OUT/best.pt" ]; then
  python xbench.py --data "$DATA" --split test --ckpt "$OUT/best.pt" --tag "$TAG" \
    --protocol full --groups coral,euvp,uieb --device cuda --out "$RES"
  python probe_finessm_maps.py --data "$DATA" --ckpt "$OUT/best.pt" \
    --out "$RES/finessm_map_stats_dcnres_${LOW}.json" --per-group 24 --device cuda
fi
echo "[F_DCNRES_${ARM}] done $(date '+%F %T')"
