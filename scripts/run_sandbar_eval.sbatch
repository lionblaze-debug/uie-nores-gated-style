#!/usr/bin/env bash
#SBATCH --job-name=phys_SANDBAR
#SBATCH --partition=gpu
#SBATCH --account=zhangyu6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=arc_SANDBAR.log

set -uo pipefail
source /project/liuziang/ARC-Depth/scripts/hpc_env.sh
cd /project/liuziang/ARC-Depth/phys_head
export PYTHONPATH=/project/liuziang/ARC-Depth/phys_head/external/pylibs:$PYTHONPATH
export OMP_NUM_THREADS=6
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python -u eval_external_sandbar.py \
  --sandbar-root /project/liuziang/ARC-Depth/phys_head/external/SandBAR/SandBAR \
  --ckpt /project/liuziang/ARC-Depth/phys_head/external/SandBAR/SandBAR/weights/sandbar_checkpoint.pkl \
  --data /project/liuziang/datasets/enhance/enhance_dataset \
  --names-npz results_E/d6_nores.npz \
  --out results_E/stage0_sandbar.json \
  --npz results_E/stage0_sandbar.npz \
  --device cuda
rc=$?
echo "[sandbar-sbatch] exit=$rc $(date '+%F %T')"
exit $rc
