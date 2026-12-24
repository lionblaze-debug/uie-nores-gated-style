#!/usr/bin/env bash
#SBATCH --job-name=phys_P14R3
#SBATCH --partition=gpu
#SBATCH --account=zhangyu6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=05:00:00
#SBATCH --output=arc_P14REFIT3.log
set -uo pipefail
source /project/liuziang/ARC-Depth/scripts/hpc_env.sh
cd /project/liuziang/ARC-Depth/phys_head
export OMP_NUM_THREADS=6
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DATA=/project/liuziang/datasets/enhance/enhance_dataset
echo "[p14refit3] start $(date '+%F %T') host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)"
python -u refit_p14_on_v2.py \
  --data "$DATA" \
  --ckpt runs/F_STAGED3/best.pt \
  --cache results_E/refit_cache_staged3.pt \
  --out results_E/p14_refit_v3.json \
  --npz results_E/p14_refit_v3.npz \
  --save-heads results_E/p14_refit_v3_heads.pt \
  --tag p14_refit_v3 --tau 0.8
rc=$?
echo "[p14refit3] exit=$rc $(date '+%F %T')"
