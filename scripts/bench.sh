#!/usr/bin/env bash
# 20-step throughput probe on the HPC A100 (bs16, crop 256, phys head).
set -uo pipefail
source /project/liuziang/ARC-Depth/scripts/hpc_env.sh
cd /project/liuziang/ARC-Depth/phys_head
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
lscpu | grep -E "Model name|^CPU\(s\):"; export OMP_NUM_THREADS=8
python train_enh_gpu.py \
  --data /project/liuziang/datasets/enhance/enhance_dataset \
  --crop-size 256 --batch-size 16 --workers 8 --max-steps 20 \
  --amp --phys-head --phys-a-learn --phys-rec-weight 0.1 \
  --wide --deep --fdfef --ssm --output ./smoke_run 2>&1 | grep -E "bench|phys|model|gpu"
