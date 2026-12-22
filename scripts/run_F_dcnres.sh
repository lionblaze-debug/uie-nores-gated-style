#!/usr/bin/env bash
# Step 1 / P0-B: frozen NORES + lightweight deformable-conv *residual* adapter
# (offsets +-2 px, per-tap mask, residual <= 0.1*tanh, deg_stem features only,
# U not used).  Adapter-only training, 5 epochs, lr 1e-3, frozen NORES init.
set -uo pipefail
source /project/liuziang/ARC-Depth/scripts/hpc_env.sh
cd /project/liuziang/ARC-Depth/phys_head

DATA=/project/liuziang/datasets/enhance/enhance_dataset
INIT=/project/liuziang/ARC-Depth/phys_head/runs/F_nores/best.pt
OUT=/project/liuziang/ARC-Depth/phys_head/runs/F_DCNRES
RES=/project/liuziang/ARC-Depth/phys_head/results_E
mkdir -p "$OUT" "$RES"

COMMON="--data $DATA --crop-size 256 --batch-size 48 --epochs 5 --lr 1e-3 \
--workers 8 --log-every 40 --wide --deep --fdfef --ssm \
--perceptual --amp --source-weight video=5 --init $INIT --resume"

echo "[F_DCNRES] start $(date '+%F %T') host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)"
python train_enh_gpu.py $COMMON \
  --finessm --finessm-nores --finessm-dcnres --finessm-dcnres-l2 0.02 \
  --finessm-ch 48 --finessm-grid 16 --finessm-state 16 --finessm-expand 1 \
  --output "$OUT"
rc=$?
echo "[F_DCNRES] train exit=$rc $(date '+%F %T')"
if [ "$rc" = "0" ] && [ -f "$OUT/best.pt" ]; then
  python xbench.py --data "$DATA" --split test --ckpt "$OUT/best.pt" --tag EBASE-DCNRES \
    --protocol full --groups coral,euvp,uieb --device cuda --out "$RES"
  python probe_finessm_maps.py --data "$DATA" --ckpt "$OUT/best.pt" \
    --out "$RES/finessm_map_stats_dcnres.json" --per-group 24 --device cuda
fi
echo "[F_DCNRES] done $(date '+%F %T')"
