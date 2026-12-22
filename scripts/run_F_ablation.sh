#!/usr/bin/env bash
# Ablation runner: diag | nou  (same E-A / F-B recipe, seed 42, init Multi-V7-best.pt)
set -uo pipefail
source /project/liuziang/ARC-Depth/scripts/hpc_env.sh
cd /project/liuziang/ARC-Depth/phys_head

CASE="${1:?usage: run_F_ablation.sh diag|nou}"
case "$CASE" in
  diag) EXTRA="--finessm-diag"; TAG=EBASE-DIAG ;;
  nou)  EXTRA="--finessm-nou";  TAG=EBASE-NOU ;;
  *) echo "unknown case $CASE" >&2; exit 2 ;;
esac

DATA=/project/liuziang/datasets/enhance/enhance_dataset
INIT=/project/liuziang/ARC-Depth/phys_head/init/Multi-V7-best.pt
OUT=/project/liuziang/ARC-Depth/phys_head/runs/F_${CASE}
RES=/project/liuziang/ARC-Depth/phys_head/results_E
mkdir -p "$OUT" "$RES"

COMMON="--data $DATA --crop-size 256 --batch-size 48 --epochs 30 --lr 2e-4 \
--workers 8 --log-every 40 --wide --deep --fdfef --ssm \
--perceptual --amp --source-weight video=5 --init $INIT --resume"

echo "[F-${CASE}] start $(date '+%F %T') host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)"
python train_enh_gpu.py $COMMON --finessm $EXTRA \
  --finessm-ch 48 --finessm-grid 16 --finessm-state 16 --finessm-expand 1 \
  --output "$OUT"
rc=$?
echo "[F-${CASE}] train exit=$rc $(date '+%F %T')"
if [ "$rc" = "0" ] && [ -f "$OUT/best.pt" ]; then
  python xbench.py --data "$DATA" --split test --ckpt "$OUT/best.pt" --tag "$TAG" \
    --protocol full --groups coral,euvp,uieb --device cuda --out "$RES"
  python probe_finessm_maps.py --data "$DATA" --ckpt "$OUT/best.pt" \
    --out "$RES/finessm_map_stats_${CASE}.json" --per-group 24 --device cuda
fi
echo "[F-${CASE}] done $(date '+%F %T')"
