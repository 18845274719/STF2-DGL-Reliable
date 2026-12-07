"""Parameter sensitivity experiments (§5.1).

Runs the full method (A8, dual-confidence edge fusion) across a sweep of
perturbation strengths (perturb_std), reusing a fixed pretrained checkpoint so
that only the studied hyperparameter varies. Results are saved with a `pstd`
tag so each value is kept separate.

Usage:
    python run_sensitivity.py --dataset PSM --seed 42 \
        --ckpt checkpoint/PSM_seed42_pretrain.pth \
        --perturb_stds 0.005 0.01 0.02 0.05 0.1
"""
import argparse
import os
import subprocess
import sys

from run_exp import ABLATION_MODES  # noqa: F401 (sanity import)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', type=str, default='PSM')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--ckpt', type=str, required=True)
    p.add_argument('--perturb_stds', nargs='+', type=float,
                   default=[0.005, 0.01, 0.02, 0.05, 0.1])
    p.add_argument('--n_perturb', type=int, default=3)
    p.add_argument('--finetune_epochs', type=int, default=15)
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--window_size', type=int, default=60)
    p.add_argument('--stride_size', type=int, default=10)
    p.add_argument('--topk', type=int, default=5)
    p.add_argument('--eta', type=float, default=0.01)
    p.add_argument('--out_dir', type=str, default='exp_results_sensitivity')
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    for pstd in args.perturb_stds:
        tag = f'pstd{pstd:g}'
        out_file = os.path.join(args.out_dir,
                                f'{args.dataset}_seed{args.seed}_A8_{tag}.json')
        if os.path.exists(out_file):
            print(f'[skip] {out_file} exists')
            continue
        cmd = [sys.executable, 'run_exp.py',
               '--dataset', args.dataset, '--seed', str(args.seed),
               '--mode', 'A8',
               '--finetune_epochs', str(args.finetune_epochs),
               '--ckpt', args.ckpt,
               '--perturb_std', str(pstd),
               '--n_perturb', str(args.n_perturb),
               '--batch_size', str(args.batch_size),
               '--window_size', str(args.window_size),
               '--stride_size', str(args.stride_size),
               '--topk', str(args.topk),
               '--eta', str(args.eta),
               '--out_dir', args.out_dir,
               '--tag', tag]
        print('=' * 100, flush=True)
        print('RUN:', ' '.join(cmd), flush=True)
        print('=' * 100, flush=True)
        r = subprocess.run(cmd)
        print(f'[exit {r.returncode}] perturb_std={pstd}', flush=True)


if __name__ == '__main__':
    main()
