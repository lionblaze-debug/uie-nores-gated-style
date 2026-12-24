#!/usr/bin/env bash
#SBATCH --job-name=phys_P14FM3
#SBATCH --partition=gpu
#SBATCH --account=zhangyu6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=arc_P14FM3.log
set -uo pipefail
source /project/liuziang/ARC-Depth/scripts/hpc_env.sh
cd /project/liuziang/ARC-Depth/phys_head
export OMP_NUM_THREADS=6
echo "[p14fm3] start $(date '+%F %T') host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)"
python -u fullmetrics_refit_v2.py \
  --cache results_E/refit_cache_staged3.pt \
  --npz results_E/p14_refit_v3.npz \
  --out results_E/p14_refit_v3_fullmetrics.json \
  --npz-out results_E/p14_refit_v3_fullmetrics.npz \
  --tau 0.8
rc=$?
echo "[p14fm3] exit=$rc $(date '+%F %T')"
