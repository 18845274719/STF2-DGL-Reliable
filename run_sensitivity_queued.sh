#!/bin/bash
# Queue the perturbation-strength sensitivity experiment to run as soon as the
# GPU is free (i.e., right after the main reduced grid finishes), avoiding
# VRAM contention on the 4GB GTX 1650.
cd "$(dirname "$0")"

echo "[sensitivity] waiting for the main grid (run_all.py) to finish..."
while true; do
  grid_running=$(wmic process where "name='python.exe'" get CommandLine 2>/dev/null | grep -c "run_all.py")
  if [ "$grid_running" -eq 0 ]; then
    sleep 30
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
    if [ -n "$used" ] && [ "$used" -lt 800 ]; then
      echo "[sensitivity] grid finished, GPU free (${used}MB), starting."
      break
    fi
  fi
  sleep 60
done

# PSM seed 42 first (primary dataset where A8 underperformed)
python run_sensitivity.py \
    --dataset PSM --seed 42 \
    --ckpt checkpoint/PSM_seed42_pretrain.pth \
    --perturb_stds 0.005 0.01 0.02 0.05 0.1 \
    2>&1 | tee sensitivity_PSM.log

# SMD machine-1-1 seed 42 (cross-dataset check)
python run_sensitivity.py \
    --dataset machine-1-1 --seed 42 \
    --ckpt checkpoint/machine-1-1_seed42_pretrain.pth \
    --perturb_stds 0.005 0.01 0.02 0.05 0.1 \
    2>&1 | tee sensitivity_machine-1-1.log

echo "[sensitivity] ALL DONE"
