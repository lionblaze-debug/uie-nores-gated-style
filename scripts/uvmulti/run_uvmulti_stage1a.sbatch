#!/usr/bin/env bash
#SBATCH --job-name=phys_UV_S1A
#SBATCH --partition=a100x4
#SBATCH --account=zhangyu6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --output=arc_UV_STAGE1A.log
set -uo pipefail
source /project/liuziang/ARC-Depth/scripts/hpc_env.sh
cd /project/liuziang/ARC-Depth/phys_head
export PYTHONPATH=/project/liuziang/ARC-Depth/phys_head/external/pylibs:${PYTHONPATH:-}
export OMP_NUM_THREADS=6
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "[uv-s1a] start $(date '+%F %T') host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)"
python -u probe_uvmulti_temporal_oracle.py \
  --data /project/liuziang/datasets/UVMulti_stage0 \
  --ckpt runs/F_nores/best.pt \
  --out results_E/uvmulti_stage1a \
  --cache-batch 2 --batch 32 --epochs 40 --eval-every 4 \
  --seeds 42,43,44 --heads center,nbr,rand,gtnbr --device cuda
rc=$?
echo "[uv-s1a] exit=$rc $(date '+%F %T')"
