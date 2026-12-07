"""Comparison baselines (fair reproduction on the same data + protocol).

Currently supports MTGFlow (AAAI 2023) using the model shipped in the
STF2-DGL repo (`models/MTGFLOW_ori.py`). GDN can be added once its code is
available (github.com/d-ailin/GDN).

Protocol matches run_exp.py: same window/stride, same train/val split, score =
Flow negative log-likelihood, threshold = 99% quantile of validation scores.
"""
import argparse
import json
import os
import random

import numpy as np
import torch
from torch.nn.utils import clip_grad_value_

from exp_data import build_loaders
from models.MTGFLOW_ori import MTGFLOW
from utils.metrics import compute_metrics


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model', type=str, default='MTGFlow', choices=['MTGFlow'])
    p.add_argument('--dataset', type=str, default='PSM')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--window_size', type=int, default=60)
    p.add_argument('--stride_size', type=int, default=1)
    p.add_argument('--train_split', type=float, default=0.8)
    p.add_argument('--val_ratio', type=float, default=0.2)
    p.add_argument('--k', type=int, default=10)
    p.add_argument('--alpha', type=float, default=0.5)
    p.add_argument('--n_blocks', type=int, default=1)
    p.add_argument('--hidden_size', type=int, default=32)
    p.add_argument('--n_hidden', type=int, default=1)
    p.add_argument('--epochs', type=int, default=40)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--threshold_percentile', type=float, default=99.0)
    p.add_argument('--out_dir', type=str, default='exp_results')
    return p.parse_args()


@torch.no_grad()
def score_loader(model, loader, device):
    model.eval()
    scores, labels = [], []
    for x_ori, _x_aug, label, _idx in loader:
        log_prob = model.test(x_ori.to(device))
        scores.append((-log_prob).cpu().numpy())
        labels.append(label.numpy())
    return np.concatenate(scores), np.concatenate(labels)


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    train_loader, val_loader, test_loader, n_sensor = build_loaders(
        args.dataset, args.batch_size, args.window_size, args.stride_size,
        args.train_split, k=args.k, alpha=args.alpha, seed=args.seed,
        val_ratio=args.val_ratio)

    model = MTGFLOW(args.n_blocks, input_size=1, hidden_size=args.hidden_size,
                    n_hidden=args.n_hidden, window_size=args.window_size,
                    n_sensor=n_sensor, dropout=0.0, model='MAF', batch_norm=False).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    for _epoch in range(args.epochs):
        model.train()
        for x_ori, _x_aug, _label, _idx in train_loader:
            x = x_ori.to(device)
            optimizer.zero_grad()
            loss = -model(x)  # maximize log-likelihood
            loss.backward()
            clip_grad_value_(model.parameters(), 1.0)
            optimizer.step()

    val_scores, val_labels = score_loader(model, val_loader, device)
    test_scores, test_labels = score_loader(model, test_loader, device)

    normal_val = val_scores[val_labels == 0]
    threshold = float(np.percentile(normal_val, args.threshold_percentile)) if len(normal_val) else float('nan')
    metrics = compute_metrics(test_scores, test_labels, threshold=threshold)

    result = {'model': args.model, 'dataset': args.dataset, 'seed': args.seed,
              'n_sensor': n_sensor, 'threshold': threshold, 'test': metrics}
    os.makedirs(args.out_dir, exist_ok=True)
    out = os.path.join(args.out_dir, f'{args.dataset}_seed{args.seed}_{args.model}.json')
    with open(out, 'w') as f:
        json.dump(result, f, indent=2, default=float)
    print(json.dumps(result, indent=2, default=float))
    print('[saved]', out)


if __name__ == '__main__':
    main()
