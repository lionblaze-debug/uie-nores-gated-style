#!/usr/bin/env bash
#SBATCH --job-name=phys_UV_S1B
#SBATCH --partition=gpu
#SBATCH --account=zhangyu6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=arc_UV_STAGE1B.log
set -uo pipefail
source /project/liuziang/ARC-Depth/scripts/hpc_env.sh
cd /project/liuziang/ARC-Depth/phys_head
export PYTHONPATH=/project/liuziang/ARC-Depth/phys_head/external/pylibs:${PYTHONPATH:-}
export OMP_NUM_THREADS=6
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT=/project/liuziang/ARC-Depth/phys_head/results_E/uvmulti_stage1b
echo "[s1b] start $(date '+%F %T') host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)"
python -u probe_uvmulti_temporal_spatial.py \
  --out "$OUT" --heads center,nbr,gtnbr,shuf --seeds 42,43,44 \
  --epochs 32 --batch 32 --crop 256 --lr 2e-4 --min-lr 1e-5 --wd 1e-4 \
  --base 24 --amp 1 --eval-every 8 --eval-batch 2 --cache-workers 8 \
  --device cuda --tag uvmulti_stage1b
rc=$?
echo "[s1b] exit=$rc $(date '+%F %T')"
