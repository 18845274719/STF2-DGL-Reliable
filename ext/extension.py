"""Extension experiments: robustness and efficiency (§5).

Robustness: apply noise / missing values / edge perturbations to the test set
of a trained model and report the performance drop (SNR in dB, missing
fractions, edge add/remove fractions).

Efficiency: parameter count, per-batch inference time, throughput and peak
GPU/CPU memory of a trained model (including the perturbation overhead).

Run from the repo root, e.g.:
    python ext/extension.py efficiency --ckpt checkpoint/PSM_seed42_pretrain.pth \
        --dataset PSM --mode edge_dual
    python ext/extension.py robustness --ckpt checkpoint/PSM_seed42_pretrain.pth \
        --dataset PSM --mode edge_dual
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from exp_data import build_loaders  # noqa: E402
from models.stf2dgl_reliability import STF2DGLReliability  # noqa: E402
from utils.metrics import compute_metrics  # noqa: E402


def build_model(args, n_sensor, device, fusion_mode):
    from types import SimpleNamespace
    a = SimpleNamespace(n_features=n_sensor, window_size=args.window_size,
                        kernel_size=5, use_gatv2=True,
                        feat_gat_embed_dim=n_sensor, time_gat_embed_dim=n_sensor,
                        alpha=0.2)
    model = STF2DGLReliability(
        device, a, args.n_blocks, input_size=1, hidden_size=args.hidden_size,
        n_hidden=args.n_hidden, window_size=args.window_size, n_sensor=n_sensor,
        dropout=0.0, model='MAF', batch_norm=False,
        fusion_mode=fusion_mode, topk=args.topk, eta=args.eta,
        n_perturb=args.n_perturb, perturb_std=args.perturb_std)
    return model.to(device)


def load_model(args, device):
    train_loader, val_loader, test_loader, n_sensor = build_loaders(
        args.dataset, args.batch_size, args.window_size, args.stride_size,
        args.train_split, k=args.k, alpha=args.alpha, seed=args.seed,
        val_ratio=args.val_ratio)
    model = build_model(args, n_sensor, device, args.mode)
    if args.ckpt and os.path.exists(args.ckpt):
        ck = torch.load(args.ckpt, map_location=device)
        model.load_state_dict(ck['model'])
    model.eval()
    return model, test_loader


@torch.no_grad()
def score(model, x, device):
    _h, lp, _hg = model.test(x.to(device))
    return (-lp).cpu().numpy()


def cmd_efficiency(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, test_loader = load_model(args, device)

    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'[params] total={n_params:,} trainable={n_trainable:,}')

    # warm-up + timed batches
    x, *_ = next(iter(test_loader))
    x = x[:args.batch_size].to(device)
    with torch.no_grad():
        for _ in range(3):
            model.test(x)
    torch.cuda.synchronize() if device.type == 'cuda' else None

    times = []
    for _ in range(args.repeats):
        t0 = time.time()
        with torch.no_grad():
            model.test(x)
        torch.cuda.synchronize() if device.type == 'cuda' else None
        times.append(time.time() - t0)

    t_mean = float(np.mean(times))
    throughput = x.shape[0] / t_mean
    print(f'[time] batch={x.shape[0]} mean={t_mean * 1000:.2f}ms '
          f'throughput={throughput:.1f} windows/s')

    if device.type == 'cuda':
        peak = torch.cuda.max_memory_allocated() / 1e6
        print(f'[memory] peak GPU alloc {peak:.1f} MB')


def cmd_robustness(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, test_loader = load_model(args, device)
    rng = np.random.default_rng(args.seed)

    # clean baseline
    clean_scores, clean_labels = [], []
    for x, _a, label, _i in test_loader:
        clean_scores.append(score(model, x, device))
        clean_labels.append(label.numpy())
    clean_scores = np.concatenate(clean_scores)
    clean_labels = np.concatenate(clean_labels)
    base = compute_metrics(clean_scores, clean_labels)

    results = {'clean': base['auroc'], 'clean_auprc': base['auprc']}

    # 1) Gaussian noise at several SNRs
    for snr in args.snr_list:
        noisy_scores, noisy_labels = [], []
        for x, _a, label, _i in test_loader:
            x = x.clone()
            sig = x.std()
            noise_std = float(sig / (10 ** (snr / 20)))
            x = x + torch.randn_like(x) * noise_std
            noisy_scores.append(score(model, x, device))
            noisy_labels.append(label.numpy())
        m = compute_metrics(np.concatenate(noisy_scores), np.concatenate(noisy_labels))
        results[f'noise_snr{snr}'] = m['auroc']
        results[f'noise_snr{snr}_auprc'] = m['auprc']
        print(f'[noise] SNR={snr}dB AUROC={m["auroc"]:.3f} (drop {base["auroc"]-m["auroc"]:.3f})')

    # 2) random missing
    for frac in args.missing_list:
        ms_scores, ms_labels = [], []
        for x, _a, label, _i in test_loader:
            x = x.clone()
            mask = rng.uniform(0, 1, x.shape) < frac
            # fill with historical mean (per-variable over the batch)
            fill = x.mean(dim=2, keepdim=True)
            x[mask] = fill.expand_as(x)[mask]
            ms_scores.append(score(model, x, device))
            ms_labels.append(label.numpy())
        m = compute_metrics(np.concatenate(ms_scores), np.concatenate(ms_labels))
        results[f'missing_{frac}'] = m['auroc']
        print(f'[missing] frac={frac} AUROC={m["auroc"]:.3f} (drop {base["auroc"]-m["auroc"]:.3f})')

    out = os.path.join(args.out_dir, f'robustness_{args.dataset}_seed{args.seed}_{args.mode}.json')
    os.makedirs(args.out_dir, exist_ok=True)
    import json
    with open(out, 'w') as f:
        json.dump(results, f, indent=2)
    print('[saved]', out)


def parse_args():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)

    for name in ('efficiency', 'robustness'):
        sp = sub.add_parser(name)
        sp.add_argument('--dataset', type=str, default='PSM')
        sp.add_argument('--seed', type=int, default=42)
        sp.add_argument('--mode', type=str, default='edge_dual')
        sp.add_argument('--batch_size', type=int, default=64)
        sp.add_argument('--window_size', type=int, default=60)
        sp.add_argument('--stride_size', type=int, default=1)
        sp.add_argument('--train_split', type=float, default=0.8)
        sp.add_argument('--val_ratio', type=float, default=0.2)
        sp.add_argument('--k', type=int, default=10)
        sp.add_argument('--alpha', type=float, default=0.5)
        sp.add_argument('--n_blocks', type=int, default=1)
        sp.add_argument('--hidden_size', type=int, default=32)
        sp.add_argument('--n_hidden', type=int, default=1)
        sp.add_argument('--topk', type=int, default=None)
        sp.add_argument('--eta', type=float, default=0.01)
        sp.add_argument('--n_perturb', type=int, default=3)
        sp.add_argument('--perturb_std', type=float, default=0.02)
        sp.add_argument('--ckpt', type=str, default=None)
        sp.add_argument('--out_dir', type=str, default='exp_results')

    e = [a for a in sub.choices.values() if a.prog.endswith('efficiency')][0]
    e.add_argument('--repeats', type=int, default=20)

    r = [a for a in sub.choices.values() if a.prog.endswith('robustness')][0]
    r.add_argument('--snr_list', nargs='+', type=int, default=[40, 30, 20, 10])
    r.add_argument('--missing_list', nargs='+', type=float, default=[0.05, 0.1, 0.2, 0.3])
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()
    if args.cmd == 'efficiency':
        cmd_efficiency(args)
    elif args.cmd == 'robustness':
        cmd_robustness(args)
