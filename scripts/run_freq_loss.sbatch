#!/usr/bin/env bash
#SBATCH --job-name=phys_FREQLOSS
#SBATCH --partition=gpu
#SBATCH --account=zhangyu6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --output=arc_FREQLOSS.log

set -uo pipefail
source /project/liuziang/ARC-Depth/scripts/hpc_env.sh
cd /project/liuziang/ARC-Depth/phys_head
export OMP_NUM_THREADS=6

python -u finetune_freq_loss.py \
  --data /project/liuziang/datasets/enhance/enhance_dataset \
  --ckpt runs/F_nores/best.pt \
  --out-dir runs/F_FREQLOSS \
  --out-json results_E/freq_loss.json \
  --test-npz results_E/freq_loss_test.npz \
  --base-test-npz results_E/stagea_diag.npz \
  --epochs 8 --lr 5e-5 --batch 48 --crop 256 --workers 6 \
  --wd 1e-4 --perceptual-weight 0.05 --grad-weight 0.1 \
  --fft-w 0.1 --fft-scales 1,2,4 --source-weight video=5 \
  --val-coral 30 --val-uieb 40 --val-euvp 60 --val-seed 0 --eval-every 2 \
  --test-coral 74 --test-uieb 89 --test-euvp 120 --test-seed 42 \
  --seed 42 --tag freq_loss
rc=$?
echo "[fl-sbatch] exit=$rc $(date '+%F %T')"
exit $rc
