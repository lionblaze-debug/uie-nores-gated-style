#!/usr/bin/env bash
#SBATCH --job-name=phys_UV_AUDIT
#SBATCH --partition=9a14a
#SBATCH --account=zhangyu6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:40:00
#SBATCH --output=arc_UV_STAGE0_AUDIT.log
set -uo pipefail
source /project/liuziang/ARC-Depth/scripts/hpc_env.sh
cd /project/liuziang/ARC-Depth/phys_head
export OMP_NUM_THREADS=8
echo "[uv-audit] start $(date '+%F %T') host=$(hostname)"
python -u uvm_stage0_audit.py \
  --root /project/liuziang/datasets/UVMulti_stage0 \
  --out /project/liuziang/datasets/UVMulti_stage0/stage0_audit.json
rc=$?
echo "[uv-audit] exit=$rc $(date '+%F %T')"
