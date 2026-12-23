#!/usr/bin/env bash
#SBATCH --job-name=phys_UV_EXT16
#SBATCH --partition=a100x4
#SBATCH --account=zhangyu6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --output=arc_UV_EXT16.log
# Expand train videos 8 -> 16 (adds video5,24,40,62,84,100,123,137), rebuild
# y0/gt cache (reuse old 14-video rows), build aligned cache, then rerun the
# Stage-1C base32/64ep center vs nbr comparison on 3 seeds.
set -uo pipefail
source /project/liuziang/ARC-Depth/scripts/hpc_env.sh
cd /project/liuziang/ARC-Depth/phys_head
export PYTHONPATH=/project/liuziang/ARC-Depth/phys_head/external/pylibs:${PYTHONPATH:-}
export OMP_NUM_THREADS=6
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT=/project/liuziang/ARC-Depth/phys_head/results_E/uvmulti_ext
mkdir -p "$OUT"
echo "[ext16] start $(date '+%F %T') host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)"
python -u build_uvmulti_ext_cache.py \
  --data /project/liuziang/datasets/UVMulti_stage0 \
  --old-cache /project/liuziang/ARC-Depth/phys_head/results_E/uvmulti_stage1a/cache \
  --out "$OUT/stage1a_cache" --ckpt runs/F_nores/best.pt --batch 8 --device cuda
rc1=$?
echo "[ext16] cache rc=$rc1 $(date '+%F %T')"
if [ "$rc1" != "0" ]; then echo "[ext16] cache failed"; exit "$rc1"; fi
python -u probe_uvmulti_temporal_spatial.py \
  --data /project/liuziang/datasets/UVMulti_stage0 \
  --stage1a-cache "$OUT/stage1a_cache" \
  --out "$OUT" \
  --heads center,nbr --seeds 42,43,44 \
  --epochs 64 --batch 32 --crop 256 --lr 2e-4 --min-lr 1e-5 --wd 1e-4 \
  --base 32 --amp 1 --eval-every 8 --eval-batch 2 --cache-workers 8 \
  --device cuda --tag uvmulti_ext16 --save-ckpt 1
rc2=$?
echo "[ext16] train rc=$rc2 $(date '+%F %T')"
echo "[ext16] ALL DONE $(date '+%F %T')"
