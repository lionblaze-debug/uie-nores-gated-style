#!/usr/bin/env bash
# F3 narrow frequency residual adapter: frozen NORES base + frequency-conditioned
# 16x16 per-cell bias residual (zero-init), 5 epochs, adapter-only training.
# Usage: bash run_F_f3.sh uieb3|base|ctrl
set -uo pipefail
source /project/liuziang/ARC-Depth/scripts/hpc_env.sh
cd /project/liuziang/ARC-Depth/phys_head

CASE="${1:?usage: run_F_f3.sh uieb3|base|ctrl}"
case "$CASE" in
  base)  SW="video=5";       TAG=EBASE-F3B; DIR=F3_base;  EXTRA="" ;;
  uieb3) SW="video=5,uieb=3"; TAG=EBASE-F3U; DIR=F3_uieb3; EXTRA="" ;;
  ctrl)  SW="video=5,uieb=3"; TAG=EBASE-F3C; DIR=F3_ctrl;  EXTRA="--finessm-fadapter-ctrl" ;;
  *) echo "unknown case $CASE" >&2; exit 2 ;;
esac

DATA=/project/liuziang/datasets/enhance/enhance_dataset
INIT=/project/liuziang/ARC-Depth/phys_head/runs/F_nores/best.pt
OUT=/project/liuziang/ARC-Depth/phys_head/runs/${DIR}
RES=/project/liuziang/ARC-Depth/phys_head/results_E
mkdir -p "$OUT" "$RES"

COMMON="--data $DATA --crop-size 256 --batch-size 48 --epochs 5 --lr 1e-3 \
--workers 8 --log-every 40 --wide --deep --fdfef --ssm \
--perceptual --amp --source-weight $SW --init $INIT --resume"

echo "[${DIR}] start $(date '+%F %T') host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)"
python train_enh_gpu.py $COMMON \
  --finessm --finessm-nores --finessm-fadapter --finessm-fadapter-spatial $EXTRA \
  --finessm-ch 48 --finessm-grid 16 --finessm-state 16 --finessm-expand 1 \
  --fadapter-batches 24 --output "$OUT"
rc=$?
echo "[${DIR}] train exit=$rc $(date '+%F %T')"
if [ "$rc" = "0" ] && [ -f "$OUT/best.pt" ]; then
  python xbench.py --data "$DATA" --split test --ckpt "$OUT/best.pt" --tag "$TAG" \
    --protocol full --groups coral,euvp,uieb --device cuda --out "$RES"
  python probe_finessm_maps.py --data "$DATA" --ckpt "$OUT/best.pt" \
    --out "$RES/finessm_map_stats_f3_${CASE}.json" --per-group 24 --device cuda
fi
echo "[${DIR}] done $(date '+%F %T')"
