#!/usr/bin/env bash
# Tiny CPU end-to-end smoke on the login node: exercises the full epoch path,
# checkpoint metadata saving, xbench loading and map probing without a GPU.
set -uo pipefail
source /project/liuziang/ARC-Depth/scripts/hpc_env.sh
cd /project/liuziang/ARC-Depth/phys_head
DATA=/project/liuziang/datasets/enhance/enhance_dataset
INIT=/project/liuziang/ARC-Depth/phys_head/init/Multi-V7-best.pt
OUT=/project/liuziang/ARC-Depth/phys_head/smoke_F_cpu
rm -rf "$OUT"
echo "[cpu] start $(date '+%F %T') host=$(hostname)"
OMP_NUM_THREADS=4 python train_enh_gpu.py --data "$DATA" --crop-size 64 --batch-size 2 \
  --epochs 1 --lr 2e-4 --workers 0 --log-every 1 --wide --deep --fdfef --ssm \
  --init "$INIT" --finessm --finessm-ch 48 --finessm-grid 8 --finessm-state 8 \
  --finessm-expand 1 --samples-per-epoch 4 --limit-val 2 --output "$OUT"
echo "[cpu] train rc=$?"
ls -la "$OUT"
python - <<'PY'
import torch
ck = torch.load('/project/liuziang/ARC-Depth/phys_head/smoke_F_cpu/best.pt', map_location='cpu', weights_only=False)
print('mode', ck.get('film_mode'), 'keys', {k: ck.get(k) for k in ('finessm_ch','finessm_grid','finessm_d_state','finessm_expand','finessm_res')})
PY
OMP_NUM_THREADS=4 python xbench.py --data "$DATA" --split test --ckpt "$OUT/best.pt" \
  --tag SMOKE-F --protocol full --groups uieb --limit 2 --device cpu --out "$OUT/eval"
echo "[cpu] xbench rc=$?"
OMP_NUM_THREADS=4 python probe_finessm_maps.py --data "$DATA" --ckpt "$OUT/best.pt" \
  --out "$OUT/eval/map_stats.json" --per-group 1 --device cpu
echo "[cpu] probe rc=$?"
echo "[cpu] done $(date '+%F %T')"
