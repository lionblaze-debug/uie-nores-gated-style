#!/usr/bin/env bash
#SBATCH --job-name=phys_RP_B
#SBATCH --partition=a100x4
#SBATCH --account=zhangyu6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=arc_RP_B.log
set -uo pipefail
source /project/liuziang/ARC-Depth/scripts/hpc_env.sh
cd /project/liuziang/ARC-Depth/phys_head
export PYTHONPATH=/project/liuziang/ARC-Depth/phys_head/external/pylibs:/C:\Users\18041\AppData\Local\Programs\WorkBuddy\versions\5.13.2\resources\app.asar.unpacked\cli\vendor\sandbox-center-runtime-kit\shim
export OMP_NUM_THREADS=6
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DATA=/project/liuziang/datasets/enhance/enhance_dataset
rm -rf runs/F_UIEB_RP_B
echo "[rp-B] start $(date '+%F %T') host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)"
python -u finetune_uieb_replay.py \
  --data "$DATA" --ckpt runs/F_nores/best.pt --out runs/F_UIEB_RP_B \
  --epochs 30 --steps 30 --batch 48 --crop 256 --lr 1e-4 --min-lr 5e-6 \
  --mix 0.50,0.45,0.05 --anchor-w 1.0 --anchor-groups euvp,coral \
  --val-batch 32 --workers 6 --seed 42 --eval-test
rc=$?
echo "[rp-B] exit=$rc $(date '+%F %T')"
