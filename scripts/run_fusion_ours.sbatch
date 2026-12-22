#!/usr/bin/env bash
#SBATCH --job-name=phys_FUSION40
#SBATCH --partition=a100x4
#SBATCH --account=zhangyu6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --output=arc_FUSION40.log

set -uo pipefail
source /project/liuziang/ARC-Depth/scripts/hpc_env.sh
cd /project/liuziang/ARC-Depth/phys_head
export OMP_NUM_THREADS=6
DATA=/project/liuziang/datasets/enhance/enhance_dataset
OUT=runs/F_FUSION_OURS
RES=/project/liuziang/ARC-Depth/phys_head/results_E

echo "[fusion40] start $(date '+%F %T') host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)"
python -u train_fusion_ours.py --data "$DATA" --out "$OUT" --epochs 40 \
  --crop-size 256 --batch-size 48 --lr 2e-4 --workers 8 --log-every 40 \
  --perceptual --amp --source-weight video=5 --seed 42
rc=$?
echo "[fusion40] train exit=$rc $(date '+%F %T')"
if [ -f "$OUT/best.pt" ]; then
  python -u eval_fusion_ours.py --data "$DATA" --ckpt "$OUT/best.pt" \
    --names-npz results_E/d6_nores.npz --out "$RES/FUSION_OURS__full.json" \
    --npz "$RES/FUSION_OURS__full.npz"
  echo "[fusion40] eval exit=$? $(date '+%F %T')"
fi
echo "[fusion40] done $(date '+%F %T')"
