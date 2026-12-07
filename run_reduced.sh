#!/bin/bash
# Reduced-scale experiment: validate the full method chain (baseline + A1-A8)
# on PSM + 3 SMD machines, 3 seeds, 50/15 epochs, stride 10 (baseline default).
cd "$(dirname "$0")"
python run_all.py \
    --datasets PSM machine-1-1 machine-2-1 machine-3-1 \
    --seeds 42 52 62 \
    --pretrain_epochs 50 \
    --finetune_epochs 15 \
    --batch_size 64 \
    --window_size 60 \
    --stride_size 10 \
    --topk 5 \
    2>&1 | tee reduced_grid.log
