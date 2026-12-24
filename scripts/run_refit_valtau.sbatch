#!/usr/bin/env bash
#SBATCH --job-name=phys_P14VT
#SBATCH --partition=gpu
#SBATCH --account=zhangyu6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00
#SBATCH --output=arc_P14VT.log
set -uo pipefail
source /project/liuziang/ARC-Depth/scripts/hpc_env.sh
cd /project/liuziang/ARC-Depth/phys_head
export OMP_NUM_THREADS=6
DATA=/project/liuziang/datasets/enhance/enhance_dataset
echo "[p14vt] start $(date '+%F %T') host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)"
python -u eval_refit_val_tau.py \
  --data "$DATA" \
  --ckpt runs/F_STAGED2/best.pt \
  --heads results_E/p14_refit_v2_heads.pt \
  --out results_E/p14_refit_v2_val_tau.json \
  --npz results_E/p14_refit_v2_val_tau.npz \
  --tau 0.8
rc=$?
echo "[p14vt] exit=$rc $(date '+%F %T')"
