#!/usr/bin/env bash
# 4-step smoke for --phys-perpix on the HPC A100 (must show a non-zero loss and grad path).
set -uo pipefail
source /project/liuziang/ARC-Depth/scripts/hpc_env.sh
cd /project/liuziang/ARC-Depth/phys_head
python train_enh_gpu.py \
  --data /project/liuziang/datasets/enhance/enhance_dataset \
  --crop-size 256 --batch-size 8 --workers 4 --max-steps 4 \
  --phys-head --phys-ch 32 --phys-a-learn --phys-perpix --phys-rec-weight 0.1 \
  --wide --deep --fdfef --ssm --output ./smoke_perpix 2>&1 | grep -E "phys|model|bench|Error|Traceback" | tail -5
