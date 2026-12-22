#!/usr/bin/env bash
# FineSSM arm B: E-A recipe + low-res dual-branch SSM head (degradation feats U
# + per-cell 3x3+bias colour affine + small low-res residual), identity init.
# A arm = existing E_A run (identical common recipe / seed / init).
set -uo pipefail
source /project/liuziang/ARC-Depth/scripts/hpc_env.sh
cd /project/liuziang/ARC-Depth/phys_head

DATA=/project/liuziang/datasets/enhance/enhance_dataset
INIT=/project/liuziang/ARC-Depth/phys_head/init/Multi-V7-best.pt
OUT=/project/liuziang/ARC-Depth/phys_head/runs/F_B
RES=/project/liuziang/ARC-Depth/phys_head/results_E
mkdir -p "$OUT" "$RES"

COMMON="--data $DATA --crop-size 256 --batch-size 48 --epochs 30 --lr 2e-4 \
--workers 8 --log-every 40 --wide --deep --fdfef --ssm \
--perceptual --amp --source-weight video=5 --init $INIT --resume"

echo "[F-B] start $(date '+%F %T') host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)"
python train_enh_gpu.py $COMMON \
  --finessm --finessm-ch 48 --finessm-grid 16 --finessm-state 16 --finessm-expand 1 \
  --output "$OUT"
rc=$?
echo "[F-B] train exit=$rc $(date '+%F %T')"
if [ "$rc" = "0" ] && [ -f "$OUT/best.pt" ]; then
  echo "[F-B eval] start $(date '+%F %T')"
  python xbench.py --data "$DATA" --split test --ckpt "$OUT/best.pt" --tag EBASE-B \
    --protocol full --groups coral,euvp,uieb --device cuda --out "$RES"
  echo "[F-B probe] start $(date '+%F %T')"
  python probe_finessm_maps.py --data "$DATA" --ckpt "$OUT/best.pt" \
    --out "$RES/finessm_map_stats.json" --per-group 24 --device cuda
  echo "[F-B eval] done $(date '+%F %T')"
fi
echo "[F-B] done $(date '+%F %T')"
