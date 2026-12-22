#!/usr/bin/env bash
#SBATCH --job-name=phys_RP_SM
#SBATCH --partition=a100x4
#SBATCH --account=zhangyu6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=arc_UIEB_RP_SMOKE.log
set -uo pipefail
source /project/liuziang/ARC-Depth/scripts/hpc_env.sh
cd /project/liuziang/ARC-Depth/phys_head
export PYTHONPATH=/project/liuziang/ARC-Depth/phys_head/external/pylibs:${PYTHONPATH:-}
export OMP_NUM_THREADS=6
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DATA=/project/liuziang/datasets/enhance/enhance_dataset
rm -rf runs/F_UIEB_RP_SMOKE
echo "[rp-smoke] start $(date '+%F %T') host=$(hostname)"
python -u finetune_uieb_replay.py \
  --data "$DATA" --ckpt runs/F_nores/best.pt --out runs/F_UIEB_RP_SMOKE \
  --epochs 2 --steps 4 --max-steps 2 --val-limit 128 --val-batch 32 \
  --mix 0.50,0.45,0.05 --anchor-w 0.5 --lr 1e-4 --workers 6 --eval-test --test-limit 8
rc=$?
echo "[rp-smoke] exit=$rc $(date '+%F %T')"
