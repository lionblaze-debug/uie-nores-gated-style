#!/usr/bin/env bash
#SBATCH --job-name=phys_UV_CADIAG
#SBATCH --partition=a100x4
#SBATCH --account=zhangyu6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=arc_UV_CADIAG.log
# Neighbour-channel ablation for the causal dropout models (drop50/drop75).
set -uo pipefail
source /project/liuziang/ARC-Depth/scripts/hpc_env.sh
cd /project/liuziang/ARC-Depth/phys_head
export PYTHONPATH=/project/liuziang/ARC-Depth/phys_head/external/pylibs:${PYTHONPATH:-}
export OMP_NUM_THREADS=6
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT=/project/liuziang/ARC-Depth/phys_head/results_E/uvmulti_causal_diag
mkdir -p "$OUT"
echo "[cadiag] start $(date '+%F %T') host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)"
python -u diagnose_neighbor_ablation.py --only-extra \
  --extra "drop50:/project/liuziang/ARC-Depth/phys_head/results_E/uvmulti_causal_drop50/ckpt" \
  --extra "drop75:/project/liuziang/ARC-Depth/phys_head/results_E/uvmulti_causal_drop75/ckpt" \
  --out "$OUT/causal_neighbor_ablation.json" --device cuda
rc=$?
echo "[cadiag] exit=$rc $(date '+%F %T')"
