"""Orchestrate the Chapter-3 experiment grid.

For each (dataset, seed): pretrain the baseline once, then run the equal-budget
finetune control (A1) and every ablation variant (A2..A8) from that checkpoint.

Usage:
    python run_all.py --datasets PSM SWaT --seeds 42 52 --modes A1 A2 A3 A4 A5 A6 A7 A8
    python run_all.py --datasets PSM --seeds 42 --baseline-only   # only A1, no finetune
"""
import argparse
import json
import os
import subprocess
import sys
import time

ABLATIONS = ['A1', 'A2', 'A3', 'A4', 'A5', 'A6', 'A7', 'A8']


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--datasets', nargs='+', default=['PSM'])
    p.add_argument('--seeds', nargs='+', type=int, default=[42, 52, 62, 72, 82])
    p.add_argument('--modes', nargs='+', default=ABLATIONS)
    p.add_argument('--baseline_only', action='store_true')
    p.add_argument('--pretrain_epochs', type=int, default=100)
    p.add_argument('--finetune_epochs', type=int, default=30)
    p.add_argument('--ckpt_dir', type=str, default='checkpoint')
    p.add_argument('--out_dir', type=str, default='exp_results')
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--window_size', type=int, default=60)
    p.add_argument('--stride_size', type=int, default=1)
    p.add_argument('--topk', type=int, default=None)
    p.add_argument('--eta', type=float, default=0.01)
    p.add_argument('--perturb_std', type=float, default=0.05)
    p.add_argument('--extra', type=str, default='', help='extra args appended to run_exp.py')
    return p.parse_args()


def run(cmd):
    print('\n' + '=' * 100)
    print('RUN:', ' '.join(cmd))
    print('=' * 100, flush=True)
    t0 = time.time()
    r = subprocess.run(cmd)
    print(f'[exit {r.returncode}] elapsed {time.time() - t0:.1f}s', flush=True)
    return r.returncode


def main():
    args = parse_args()
    os.makedirs(args.ckpt_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)

    for ds in args.datasets:
        for seed in args.seeds:
            ckpt = os.path.join(args.ckpt_dir, f'{ds}_seed{seed}_pretrain.pth')
            base = [sys.executable, 'run_exp.py',
                    '--dataset', ds, '--seed', str(seed),
                    '--pretrain_epochs', str(args.pretrain_epochs),
                    '--batch_size', str(args.batch_size),
                    '--window_size', str(args.window_size),
                    '--stride_size', str(args.stride_size),
                    '--topk', str(args.topk),
                    '--eta', str(args.eta),
                    '--perturb_std', str(args.perturb_std)]

            # Phase 1: pretrain (dynamic_only, no finetune)
            if not os.path.exists(ckpt):
                code = run(base + ['--mode', 'dynamic_only', '--finetune_epochs', '0',
                                   '--save_ckpt', ckpt, '--out_dir', args.out_dir])
                if code != 0:
                    print(f'[FAIL] pretrain {ds} seed {seed}')
                    continue

            if args.baseline_only:
                continue

            # Phase 2: A1 equal-budget finetune control + A2..A8
            for mode in args.modes:
                out_file = os.path.join(args.out_dir, f'{ds}_seed{seed}_{mode}.json')
                if os.path.exists(out_file):
                    print(f'[skip] {out_file} already done')
                    continue
                run(base + ['--mode', mode, '--finetune_epochs', str(args.finetune_epochs),
                            '--ckpt', ckpt, '--out_dir', args.out_dir]
                    + (args.extra.split() if args.extra else []))


if __name__ == '__main__':
    main()
