#!/bin/bash
# Formal-scale experiment: 5 seeds x 9 configs (baseline + A1-A8) x 100/30 epochs.
# Datasets: PSM, MSL, SMD (all 28 machines), SWaT, Wadi. Fast datasets first.
cd "$(dirname "$0")"
python run_all.py \
    --datasets PSM MSL \
               machine-1-1 machine-1-2 machine-1-3 machine-1-4 machine-1-5 machine-1-6 machine-1-7 machine-1-8 \
               machine-2-1 machine-2-2 machine-2-3 machine-2-4 machine-2-5 machine-2-6 machine-2-7 machine-2-8 machine-2-9 \
               machine-3-1 machine-3-2 machine-3-3 machine-3-4 machine-3-5 machine-3-6 machine-3-7 machine-3-8 machine-3-9 machine-3-10 machine-3-11 \
               SWaT Wadi \
    --seeds 42 52 62 72 82 \
    --pretrain_epochs 100 \
    --finetune_epochs 30 \
    --batch_size 64 \
    --window_size 60 \
    --stride_size 10 \
    --topk 5 \
    --eta 0.01 \
    --perturb_std 0.05 \
    --ckpt_dir checkpoint_formal \
    --out_dir exp_results_formal \
    2>&1 | tee formal_grid.log
