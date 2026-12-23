#!/usr/bin/env bash
#SBATCH --job-name=phys_UV_S1C
#SBATCH --partition=a100x4
#SBATCH --account=zhangyu6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --output=arc_UV_STAGE1C.log
set -uo pipefail
source /project/liuziang/ARC-Depth/scripts/hpc_env.sh
cd /project/liuziang/ARC-Depth/phys_head
export PYTHONPATH=/project/liuziang/ARC-Depth/phys_head/external/pylibs:${PYTHONPATH:-}
export OMP_NUM_THREADS=6
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT=/project/liuziang/ARC-Depth/phys_head/results_E/uvmulti_stage1c
mkdir -p "$OUT"
[ -e "$OUT/aligned" ] || ln -s /project/liuziang/ARC-Depth/phys_head/results_E/uvmulti_stage1b/aligned "$OUT/aligned"
echo "[s1c] start $(date '+%F %T') host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)"
python -u probe_uvmulti_stage1c_teacher.py --out "$OUT" \
  --heads center,nbr --seeds 42,43,44 \
  --epochs 64 --batch 32 --crop 256 --lr 2e-4 --min-lr 1e-5 --wd 1e-4 \
  --base 32 --amp 1 --eval-every 8 --eval-batch 2 --cache-workers 8 \
  --device cuda --tag uvmulti_stage1c --save-ckpt 1
rc=$?
echo "[s1c] exit=$rc $(date '+%F %T')"
