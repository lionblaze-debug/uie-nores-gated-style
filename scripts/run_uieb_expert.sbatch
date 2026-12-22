#!/usr/bin/env bash
#SBATCH --job-name=phys_UIEB_EXP
#SBATCH --partition=gpu
#SBATCH --account=zhangyu6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --output=arc_UIEB_EXP.log

set -uo pipefail
source /project/liuziang/ARC-Depth/scripts/hpc_env.sh
cd /project/liuziang/ARC-Depth/phys_head
export PYTHONPATH=/project/liuziang/ARC-Depth/phys_head/external/pylibs:$PYTHONPATH
export OMP_NUM_THREADS=6
DATA=/project/liuziang/datasets/enhance/enhance_dataset

echo "[uieb-exp] start $(date '+%F %T') host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)"
python -u finetune_uieb_expert.py \
  --data "$DATA" --ckpt runs/F_nores/best.pt --out runs/F_UIEB_EXP \
  --epochs 30 --lr 1e-4 --min-lr 5e-6 --batch 48 --crop 256 \
  --workers 6 --seed 42 --eval-test
echo "[uieb-exp] exit=$? $(date '+%F %T')"
