#!/usr/bin/env bash
#SBATCH --job-name=phys_NORESCONT
#SBATCH --partition=a100x4
#SBATCH --account=zhangyu6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --output=arc_NORESCONT.log

set -uo pipefail
source /project/liuziang/ARC-Depth/scripts/hpc_env.sh
cd /project/liuziang/ARC-Depth/phys_head

DATA=/project/liuziang/datasets/enhance/enhance_dataset
RES=/project/liuziang/ARC-Depth/phys_head/results_E
OUT=runs/F_nores_cont

echo "[nores-cont] start $(date '+%F %T') host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)"
rm -rf "$OUT"; mkdir -p "$OUT"
cp runs/F_nores/last.pt "$OUT/last.pt"

python - <<'PY'
import torch
p = 'runs/F_nores_cont/last.pt'
ck = torch.load(p, map_location='cpu', weights_only=False)
print('[prep] loaded epoch', ck['epoch'], 'val', ck['val_loss'],
      'train', ck.get('train_loss'))
ck['init_val_loss'] = float(ck['val_loss'])
ck['init_epoch'] = int(ck['epoch'])
for g in ck['optimizer']['param_groups']:
    g['lr'] = 1e-4
ck['resume_lr'] = 1e-4
torch.save(ck, p)
print('[prep] optimizer lr -> 1e-4; resume from epoch', ck['epoch'] + 1)
PY

python -u train_enh_gpu.py \
  --data "$DATA" --crop-size 256 --batch-size 48 --epochs 60 --lr 1e-4 \
  --workers 8 --log-every 40 --wide --deep --fdfef --ssm \
  --perceptual --amp --source-weight video=5 \
  --finessm --finessm-nores --finessm-ch 48 --finessm-grid 16 \
  --finessm-state 16 --finessm-expand 1 \
  --init runs/F_nores/best.pt --resume --output "$OUT"
rc=$?
echo "[nores-cont] train exit=$rc $(date '+%F %T')"

if [ -f "$OUT/best.pt" ]; then
  echo "[nores-cont] new best found; evaluating test full"
  python xbench.py --data "$DATA" --split test --ckpt "$OUT/best.pt" --tag CONT_NORES \
    --protocol full --groups coral,euvp,uieb --device cuda --out "$RES"
  rc2=$?
  echo "[nores-cont] test eval exit=$rc2 $(date '+%F %T')"
else
  echo "[nores-cont] no epoch beat init val loss (0.05633); skipping test eval"
fi
echo "[nores-cont] done $(date '+%F %T')"
