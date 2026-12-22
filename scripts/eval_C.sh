#!/usr/bin/env bash
# Full-resolution eval of one checkpoint on all three test groups (paired CSVs).
#   bash eval_C.sh [ckpt] [tag]
set -uo pipefail
source /project/liuziang/ARC-Depth/scripts/hpc_env.sh
cd /project/liuziang/ARC-Depth/phys_head
DATA=/project/liuziang/datasets/enhance/enhance_dataset
OUT=/project/liuziang/ARC-Depth/phys_head/results
mkdir -p "$OUT"
CKPT=${1:-runs/C_rec05/best.pt}
TAG=${2:-CREC05}
echo "[eval] host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader) ckpt=$CKPT tag=$TAG"
for G in coral uieb euvp; do
  echo "===== $TAG / $G ====="
  python xbench.py --data "$DATA" --split test --ckpt "$CKPT" --tag "$TAG-$G" \
    --protocol full --groups "$G" --device cuda --out "$OUT" 2>&1 \
    | grep -E "^(coral|uieb|euvp|ALL) |Traceback|Error|\[model\]" | tail -3
done
echo "[eval] done"
