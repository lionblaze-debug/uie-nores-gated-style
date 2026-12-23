#!/usr/bin/env bash
#SBATCH --job-name=phys_DIAG_ABL
#SBATCH --partition=gpu
#SBATCH --account=zhangyu6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00
#SBATCH --output=arc_DIAG_ABL.log
set -uo pipefail
source /project/liuziang/ARC-Depth/scripts/hpc_env.sh
cd /project/liuziang/ARC-Depth/phys_head
export PYTHONPATH=/project/liuziang/ARC-Depth/phys_head/external/pylibs:${PYTHONPATH:-}
export OMP_NUM_THREADS=6
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "[diag] start $(date '+%F %T') host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)"
python -u diagnose_neighbor_ablation.py \
  --out /project/liuziang/ARC-Depth/phys_head/results_E/uvmulti_diag/neighbor_ablation.json \
  --device cuda
rc=$?
echo "[diag] exit=$rc $(date '+%F %T')"
