#!/usr/bin/env bash
#SBATCH --job-name=phys_UIEB_RM
#SBATCH --partition=gpu
#SBATCH --account=zhangyu6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=00:40:00
#SBATCH --output=arc_UIEB_RM.log
set -uo pipefail
source /project/liuziang/ARC-Depth/scripts/hpc_env.sh
cd /project/liuziang/ARC-Depth/phys_head
export PYTHONPATH=/project/liuziang/ARC-Depth/phys_head/external/pylibs:${PYTHONPATH:-}
export OMP_NUM_THREADS=6
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DATA=/project/liuziang/datasets/enhance/enhance_dataset
RES=/project/liuziang/ARC-Depth/phys_head/results_E

echo "[uieb-rm] start $(date '+%F %T') host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)"
python -u eval_uieb_expert_metrics.py \
  --data "$DATA" \
  --ckpt runs/F_UIEB_EXP/best.pt \
  --names-npz "$RES/d6_nores.npz" \
  --out "$RES/uieb_expert_fullmetrics.json" \
  --npz "$RES/uieb_expert_fullmetrics.npz"
rc=$?
echo "[uieb-rm] exit=$rc $(date '+%F %T')"
