#!/usr/bin/env bash
#SBATCH --job-name=phys_GATEVAL
#SBATCH --partition=a100x4
#SBATCH --account=zhangyu6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --output=arc_GATEVAL.log

set -uo pipefail
source /project/liuziang/ARC-Depth/scripts/hpc_env.sh
cd /project/liuziang/ARC-Depth/phys_head
export OMP_NUM_THREADS=6

echo "[gateval-sbatch] start $(date '+%F %T') host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)"
python -u probe_gate_val.py \
  --data /project/liuziang/datasets/enhance/enhance_dataset \
  --ckpt runs/F_nores/best.pt \
  --cache results_E/d3_cache_nores.pt \
  --heads42 results_E/d3v2_nores_heads.pt \
  --heads123 results_E/d3v2_nores_s123_heads.pt \
  --heads_extra results_E/d4_nores_extra_heads.pt \
  --heads_d5 results_E/d5_nores_heads.pt \
  --heads_p9 results_E/p9_protect_heads.pt \
  --d6_npz results_E/d6_nores.npz \
  --out results_E/gate_val_p14.json \
  --npz results_E/gate_val_p14.npz \
  --clf_out results_E/gate_clf_ens.pt \
  --k_dom 5 --dom_epochs 60 --seed 42
rc=$?
echo "[gateval-sbatch] exit=$rc $(date '+%F %T')"
