#!/usr/bin/env bash
#SBATCH --job-name=phys_BNFFT
#SBATCH --partition=gpu
#SBATCH --account=zhangyu6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --output=arc_BNFFT.log

set -uo pipefail
source /project/liuziang/ARC-Depth/scripts/hpc_env.sh
cd /project/liuziang/ARC-Depth/phys_head
export OMP_NUM_THREADS=6

python -u probe_bottleneck_fft.py \
  --data /project/liuziang/datasets/enhance/enhance_dataset \
  --ckpt runs/F_nores/best.pt \
  --out-dir runs/F_BNFFT \
  --out-json results_E/bottleneck_fft.json \
  --test-npz results_E/bottleneck_fft_test.npz \
  --base-test-npz results_E/stagea_diag.npz \
  --epochs 6 --lr 1e-3 --batch 48 --crop 256 --workers 6 \
  --wd 1e-4 --perceptual-weight 0.05 --grad-weight 0.1 --source-weight video=5 \
  --val-coral 30 --val-uieb 40 --val-euvp 60 --val-seed 0 --eval-every 1 \
  --test-coral 74 --test-uieb 89 --test-euvp 120 --test-seed 42 \
  --seed 42 --tag bottleneck_fft
rc=$?
echo "[bnfft-sbatch] exit=$rc $(date '+%F %T')"
exit $rc
