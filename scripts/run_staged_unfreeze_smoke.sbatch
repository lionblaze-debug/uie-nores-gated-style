#!/usr/bin/env bash
#SBATCH --job-name=phys_STAGED_S
#SBATCH --partition=gpu
#SBATCH --account=zhangyu6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=arc_STAGED_S.log
set -uo pipefail
source /project/liuziang/ARC-Depth/scripts/hpc_env.sh
cd /project/liuziang/ARC-Depth/phys_head
export OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DATA=/project/liuziang/datasets/enhance/enhance_dataset
rm -rf runs/F_STAGED_SMOKE
echo "[staged-s] start $(date '+%F %T') host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)"
python -u finetune_backbone_staged.py \
  --data "$DATA" --ckpt runs/F_nores/best.pt --out runs/F_STAGED_SMOKE \
  --epochs 2 --stage-epochs 1,1 \
  --steps-small 2 --batch-small 8 --crop-small 256 \
  --steps-large 2 --batch-large 4 --crop-large 512 \
  --lr 3e-5 --mult-mid 0.5 --mult-early 0.25 --min-lr 2e-6 \
  --mix 0.0656,0.8768,0.0546 \
  --anchor-w 0.5 --anchor-groups euvp,coral --anchor-w-uieb 0.0 \
  --ema 0.99 --select ema --val-batch 32 --workers 0 --seed 42
rc=$?
echo "[staged-s] exit=$rc $(date '+%F %T')"
