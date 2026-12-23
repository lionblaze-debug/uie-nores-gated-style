#!/usr/bin/env bash
#SBATCH --job-name=phys_STG2P14
#SBATCH --partition=gpu
#SBATCH --account=zhangyu6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --output=arc_STG2P14.log
set -uo pipefail
source /project/liuziang/ARC-Depth/scripts/hpc_env.sh
cd /project/liuziang/ARC-Depth/phys_head
export OMP_NUM_THREADS=6
DATA=/project/liuziang/datasets/enhance/enhance_dataset
echo "[stg2p14] start $(date '+%F %T') host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)"
python -u probe_p14_fullmetrics.py \
  --data "$DATA" \
  --ckpt runs/F_STAGED2/best.pt \
  --heads42 results_E/d3v2_nores_heads.pt \
  --heads123 results_E/d3v2_nores_s123_heads.pt \
  --heads_extra results_E/d4_nores_extra_heads.pt \
  --heads_d5 results_E/d5_nores_heads.pt \
  --heads_p9 results_E/p9_protect_heads.pt \
  --d6_npz results_E/d6_nores.npz \
  --out results_E/staged2_p14_frozen.json \
  --npz results_E/staged2_p14_frozen.npz \
  --tau 0.8
rc=$?
echo "[stg2p14] exit=$rc $(date '+%F %T')"
