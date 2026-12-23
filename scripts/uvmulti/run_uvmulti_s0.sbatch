#!/usr/bin/env bash
#SBATCH --job-name=phys_UV_S0
#SBATCH --partition=a100x4
#SBATCH --account=zhangyu6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=arc_UV_S0.log
# S0 feasibility diagnostic: temporal InfoNCE encoder vs colour-stats baseline
# for predicting per-frame degradation attributes on UVMulti.
set -uo pipefail
source /project/liuziang/ARC-Depth/scripts/hpc_env.sh
cd /project/liuziang/ARC-Depth/phys_head
export PYTHONPATH=/project/liuziang/ARC-Depth/phys_head/external/pylibs:${PYTHONPATH:-}
export OMP_NUM_THREADS=6
echo "[s0] start $(date '+%F %T') host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)"
python -u s0_temporal_degradation_probe.py \
  --data /project/liuziang/datasets/UVMulti_stage0 \
  --aligned /project/liuziang/ARC-Depth/phys_head/results_E/uvmulti_ext/aligned \
  --out /project/liuziang/ARC-Depth/phys_head/results_E/uvmulti_s0 \
  --device cuda --load-workers 8 \
  --width 32 --temp 0.1 --ss-lr 3e-4 --ss-epochs 40 --steps-per-epoch 20 \
  --pairs-batch 64 --sup-epochs 30 --sup-lr 3e-4 --seeds 42,43,44 --sup-seeds 42,43
rc=$?
echo "[s0] exit=$rc $(date '+%F %T')"
