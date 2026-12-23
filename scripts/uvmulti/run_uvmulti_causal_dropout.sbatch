#!/usr/bin/env bash
#SBATCH --job-name=phys_UV_CAUSAL
#SBATCH --partition=a100x4
#SBATCH --account=zhangyu6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=05:00:00
#SBATCH --output=arc_UV_CAUSAL.log
# Causal test of the base32 neighbor-overfitting hypothesis:
# train nbr (base32, 64ep, 3 seeds) with per-sample neighbor-channel dropout
# p=0.5 and p=0.75. If overfitting to the 8 training videos is the cause, nbr
# test PSNR should move back toward/above the center baseline 20.1218.
set -uo pipefail
source /project/liuziang/ARC-Depth/scripts/hpc_env.sh
cd /project/liuziang/ARC-Depth/phys_head
export PYTHONPATH=/project/liuziang/ARC-Depth/phys_head/external/pylibs:${PYTHONPATH:-}
export OMP_NUM_THREADS=6
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for cfg in "drop50 0.50" "drop75 0.75"; do
  set -- $cfg
  name=$1; drop=$2
  OUT=/project/liuziang/ARC-Depth/phys_head/results_E/uvmulti_causal_${name}
  mkdir -p "$OUT"
  [ -e "$OUT/aligned" ] || ln -s /project/liuziang/ARC-Depth/phys_head/results_E/uvmulti_stage1b/aligned "$OUT/aligned"
  echo "[causal] start $name nbr_drop=$drop $(date '+%F %T') host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)"
  python -u probe_uvmulti_stage1c_teacher.py --out "$OUT" \
    --heads nbr --seeds 42,43,44 \
    --epochs 64 --batch 32 --crop 256 --lr 2e-4 --min-lr 1e-5 --wd 1e-4 \
    --base 32 --amp 1 --eval-every 8 --eval-batch 2 --cache-workers 8 \
    --device cuda --tag "uvmulti_causal_${name}" --save-ckpt 1 --nbr-drop "$drop"
  echo "[causal] done $name rc=$? $(date '+%F %T')"
done
echo "[causal] ALL DONE $(date '+%F %T')"
