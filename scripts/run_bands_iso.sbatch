#!/usr/bin/env bash
#SBATCH --job-name=phys_BANDS_ISO
#SBATCH --partition=a100x4
#SBATCH --account=zhangyu6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --output=arc_BANDS_iso.log

set -uo pipefail
source /project/liuziang/ARC-Depth/scripts/hpc_env.sh
cd /project/liuziang/ARC-Depth/phys_head
export OMP_NUM_THREADS=6

python -u finetune_fdfef_bands_iso.py \
  --data /project/liuziang/datasets/enhance/enhance_dataset \
  --ckpt runs/F_nores/best.pt \
  --out-dir runs/F_BANDS_ISO \
  --out-json results_E/bands_iso.json \
  --test-npz results_E/bands_iso_test.npz \
  --base-test-npz results_E/stagea_diag.npz \
  --epochs 6 --lr 2e-4 --batch 48 --crop 256 --workers 6 \
  --wd 1e-4 --perceptual-weight 0.05 --source-weight video=5 \
  --band-edges 0.25,0.55 --band-width 0.06 \
  --val-coral 30 --val-uieb 40 --val-euvp 60 --val-seed 0 --eval-every 1 \
  --test-coral 74 --test-uieb 89 --test-euvp 120 --test-seed 42 \
  --seed 42 --tag fdfef_bands_iso
rc=$?
echo "[iso-sbatch] exit=$rc $(date '+%F %T')"
exit $rc
