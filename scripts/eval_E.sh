#!/usr/bin/env bash
# Full-resolution test-set eval for the corrected E arms.
# Usage: bash eval_E.sh A|D
set -uo pipefail
ARM="${1:?usage: eval_E.sh A|D}"
source /project/liuziang/ARC-Depth/scripts/hpc_env.sh
cd /project/liuziang/ARC-Depth/phys_head

DATA=/project/liuziang/datasets/enhance/enhance_dataset
OUT=/project/liuziang/ARC-Depth/phys_head/results_E
mkdir -p "$OUT"
if [ "$ARM" = "A" ]; then TAG=EBASE-A; else TAG=EBASE-D; fi
CKPT=/project/liuziang/ARC-Depth/phys_head/runs/E_${ARM}/best.pt
echo "[eval] $(date '+%F %T') host=$(hostname) arm=$ARM ckpt=$CKPT"
python xbench.py --data "$DATA" --split test --ckpt "$CKPT" --tag "$TAG" \
  --protocol full --groups coral,euvp,uieb --device cuda --out "$OUT"
echo "[eval] done $(date '+%F %T')"
