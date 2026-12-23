#!/usr/bin/env bash
#SBATCH --job-name=phys_UV_S2A
#SBATCH --partition=gpu
#SBATCH --account=zhangyu6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --output=arc_UV_STAGE2A.log
set -uo pipefail
source /project/liuziang/ARC-Depth/scripts/hpc_env.sh
cd /project/liuziang/ARC-Depth/phys_head
export PYTHONPATH=/project/liuziang/ARC-Depth/phys_head/external/pylibs:${PYTHONPATH:-}
export OMP_NUM_THREADS=6
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT=/project/liuziang/ARC-Depth/phys_head/results_E/uvmulti_stage2a
echo "[s2a] start $(date '+%F %T') host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)"
python -u probe_uvmulti_stage2_distill.py --out "$OUT" \
  --seed 42 --kd-w 0.5,1.0 --epochs 32 --batch 32 --crop 256 --base 24 \
  --lr 2e-4 --min-lr 1e-5 --wd 1e-4 --eval-every 8 --eval-batch 2 \
  --amp 1 --device cuda --tag uvmulti_stage2a
rc=$?
echo "[s2a] exit=$rc $(date '+%F %T')"
