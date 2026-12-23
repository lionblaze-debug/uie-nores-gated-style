#!/usr/bin/env bash
#SBATCH --job-name=phys_UV_S0B
#SBATCH --partition=gpu
#SBATCH --account=zhangyu6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=02:30:00
#SBATCH --output=arc_UV_S0B.log
# S0b: second-chance temporal-prior probe + NORES degradation head (U) features,
# 48 train videos (54 total), low-res flow temporal instability.
set -uo pipefail
source /project/liuziang/ARC-Depth/scripts/hpc_env.sh
cd /project/liuziang/ARC-Depth/phys_head
export PYTHONPATH=/project/liuziang/ARC-Depth/phys_head/external/pylibs:${PYTHONPATH:-}
export OMP_NUM_THREADS=6
echo "[s0b] start $(date '+%F %T') host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)"
python -u s0b_temporal_prior_probe.py \
  --data /project/liuziang/datasets/UVMulti_stage0 \
  --manifest /project/liuziang/datasets/UVMulti_stage0/manifest_54.csv \
  --tar-extra /project/liuziang/datasets/uvmulti_extra32.tar \
  --ckpt runs/F_nores/best.pt \
  --out /project/liuziang/ARC-Depth/phys_head/results_E/uvmulti_s0b \
  --device cuda --load-workers 8 --width 32 --temp 0.1 --ss-lr 3e-4 \
  --ss-epochs 30 --steps-per-epoch 40 --pairs-batch 64 \
  --sup-epochs 30 --sup-lr 3e-4 --seeds 42,43,44 --sup-seeds 42,43
rc=$?
echo "[s0b] exit=$rc $(date '+%F %T')"
