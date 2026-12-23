#!/usr/bin/env bash
#SBATCH --job-name=phys_STAGED2
#SBATCH --partition=gpu
#SBATCH --account=zhangyu6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=arc_STAGED2.log
set -uo pipefail
source /project/liuziang/ARC-Depth/scripts/hpc_env.sh
cd /project/liuziang/ARC-Depth/phys_head
export OMP_NUM_THREADS=6
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DATA=/project/liuziang/datasets/enhance/enhance_dataset
rm -rf runs/F_STAGED2
echo "[staged2] start $(date '+%F %T') host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)"
python -u finetune_backbone_staged.py \
  --data "$DATA" --ckpt runs/F_nores/best.pt --out runs/F_STAGED2 \
  --epochs 30 --phase-ratio 3,5,12 \
  --steps-small 16 --batch-small 48 --crop-small 256 \
  --steps-large 12 --batch-large 12 --crop-large 512 \
  --lr 1e-4 --mult-mid 0.5 --mult-early 0.25 --min-lr 2e-6 \
  --mix 0.0656,0.8768,0.0546 \
  --anchor-w 0.2 --anchor-groups euvp --anchor-w-uieb 0.0 \
  --euvp-floor-tol 0.03 \
  --ema 0.99 --select ema --val-batch 32 --workers 6 --seed 42 --eval-test
rc=$?
echo "[staged2] exit=$rc $(date '+%F %T')"
