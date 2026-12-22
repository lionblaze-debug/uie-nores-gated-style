#!/usr/bin/env bash
# Hybrid arm: FineSSM with BOTH the per-cell 3x3+bias colour affine (NORES)
# and the deformable 3x3 conv spatial branch (DCN), sharing the low-res SSM
# colour feature.  Same E-A recipe, seed 42, init Multi-V7-best.pt.
# Usage: bash run_F_hybrid.sh seq|dcn_first|par
set -uo pipefail
source /project/liuziang/ARC-Depth/scripts/hpc_env.sh
cd /project/liuziang/ARC-Depth/phys_head

CASE="${1:?usage: run_F_hybrid.sh seq|dcn_first|par}"
case "$CASE" in
  seq)       TAG=EBASE-HSEQ;  DIR=F_HSEQ  ;;
  dcn_first) TAG=EBASE-HDCNF; DIR=F_HDCNF ;;
  par)       TAG=EBASE-HPAR;  DIR=F_HPAR  ;;
  *) echo "unknown case $CASE" >&2; exit 2 ;;
esac

DATA=/project/liuziang/datasets/enhance/enhance_dataset
INIT=/project/liuziang/ARC-Depth/phys_head/init/Multi-V7-best.pt
OUT=/project/liuziang/ARC-Depth/phys_head/runs/${DIR}
RES=/project/liuziang/ARC-Depth/phys_head/results_E
mkdir -p "$OUT" "$RES"

COMMON="--data $DATA --crop-size 256 --batch-size 48 --epochs 30 --lr 2e-4 \
--workers 8 --log-every 40 --wide --deep --fdfef --ssm \
--perceptual --amp --source-weight video=5 --init $INIT --resume"

echo "[${DIR}] start $(date '+%F %T') host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)"
python train_enh_gpu.py $COMMON \
  --finessm --finessm-nores --finessm-hybrid --finessm-hybrid-mode "$CASE" \
  --finessm-ch 48 --finessm-grid 16 --finessm-state 16 --finessm-expand 1 \
  --output "$OUT"
rc=$?
echo "[${DIR}] train exit=$rc $(date '+%F %T')"
if [ "$rc" = "0" ] && [ -f "$OUT/best.pt" ]; then
  python xbench.py --data "$DATA" --split test --ckpt "$OUT/best.pt" --tag "$TAG" \
    --protocol full --groups coral,euvp,uieb --device cuda --out "$RES"
  python probe_finessm_maps.py --data "$DATA" --ckpt "$OUT/best.pt" \
    --out "$RES/finessm_map_stats_hybrid_${CASE}.json" --per-group 24 --device cuda
fi
echo "[${DIR}] done $(date '+%F %T')"
