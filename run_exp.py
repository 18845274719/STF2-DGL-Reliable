"""Chapter-3 experiment runner for structure-reliability-aware STF²-DGL.

Two phases:

  Phase 1 — pretrain the baseline (fusion_mode=dynamic_only, no finetune):
      python run_exp.py --dataset PSM --seed 42 --mode dynamic_only \\
          --finetune_epochs 0 --save_ckpt checkpoint/PSM_seed42_pretrain.pth

  Phase 2 — freeze the graph generator, build the stable prior and finetune
  one of the ablation variants (A1..A8):
      python run_exp.py --dataset PSM --seed 42 --mode edge_dual \\
          --finetune_epochs 30 --ckpt checkpoint/PSM_seed42_pretrain.pth

The anomaly score is the Flow negative log-likelihood (higher = more
anomalous). The threshold is the 99% quantile of the validation scores.
"""
import argparse
import json
import os
import random

import numpy as np
import torch
from torch.nn.utils import clip_grad_value_

from exp_data import build_loaders
from models.stf2dgl_reliability import STF2DGLReliability
from models.reliability import build_stable_graph, calibrate_tau_d
from utils.metrics import compute_metrics

# Ablation variants -> fusion mode
ABLATION_MODES = {
    'A1': 'dynamic_only',   # original dynamic graph (equal-budget finetune control)
    'A2': 'stable_only',    # long-term stable graph only
    'A3': 'fixed',          # stable + dynamic fixed (equal) fusion
    'A4': 'global_drift',   # global-drift graph fusion
    'A5': 'node',           # node-level reliability fusion
    'A6': 'stable_conf',    # only stable edge confidence
    'A7': 'dyn_conf',       # only dynamic edge reliability
    'A8': 'edge_dual',      # dual-confidence edge fusion (full method)
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', type=str, default='PSM')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--mode', type=str, default='dynamic_only',
                   help="fusion mode or an ablation key (A1..A8)")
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

    p.add_argument('--pretrain_epochs', type=int, default=100)
    p.add_argument('--finetune_epochs', type=int, default=0)
    p.add_argument('--ckpt_interval', type=int, default=10,
                   help='save a resumable pretrain checkpoint every N epochs')
    p.add_argument('--lr', type=float, default=2e-3)
    p.add_argument('--weight_decay', type=float, default=5e-4)
    p.add_argument('--v_latent', type=float, default=0.01)
    p.add_argument('--loss_w_ne', type=float, default=5.0)
    p.add_argument('--loss_w_po', type=float, default=1.0)

    # reliability / fusion hyperparameters
    p.add_argument('--topk', type=int, default=None)
    p.add_argument('--eta', type=float, default=0.01)
    p.add_argument('--n_perturb', type=int, default=3)
    p.add_argument('--perturb_std', type=float, default=0.02)
    p.add_argument('--n_calib_windows', type=int, default=400,
                   help='max train windows used to calibrate tau_d')

    p.add_argument('--threshold_percentile', type=float, default=99.0)

    p.add_argument('--ckpt', type=str, default=None, help='pretrained checkpoint')
    p.add_argument('--save_ckpt', type=str, default=None)
    p.add_argument('--out_dir', type=str, default='exp_results')
    p.add_argument('--device', type=str, default='auto')
    p.add_argument('--tag', type=str, default='', help='suffix appended to result filename')
    return p.parse_args()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(args, n_sensor, device, fusion_mode):
    class _Args:
        pass
    a = _Args()
    for name in ('n_features', 'window_size', 'kernel_size', 'use_gatv2',
                 'feat_gat_embed_dim', 'time_gat_embed_dim', 'alpha'):
        setattr(a, name, getattr(args, name, None))
    a.n_features = n_sensor
    a.window_size = args.window_size
    a.kernel_size = getattr(args, 'kernel_size', 5)
    a.use_gatv2 = True
    a.feat_gat_embed_dim = n_sensor
    a.time_gat_embed_dim = n_sensor
    a.alpha = 0.2

    model = STF2DGLReliability(
        device, a, args.n_blocks, input_size=1, hidden_size=args.hidden_size,
        n_hidden=args.n_hidden, window_size=args.window_size, n_sensor=n_sensor,
        dropout=0.0, model='MAF', batch_norm=False,
        fusion_mode=fusion_mode, topk=args.topk, eta=args.eta,
        n_perturb=args.n_perturb, perturb_std=args.perturb_std,
    )
    return model.to(device)


def train_step(model, x_ori, x_aug, args, optimizer):
    device = next(model.parameters()).device
    x_ori = x_ori.to(device)
    x_aug = x_aug.to(device)
    x_all = torch.cat([x_ori, x_aug], dim=0)

    optimizer.zero_grad()
    hid, log_prob_mean, _, _ = model(x_all)

    loss_mani_po, loss_mani_ne = model.LossManifold(
        input_data=x_all.reshape(x_all.shape[0], -1),
        latent_data=hid.reshape(x_all.shape[0], -1),
        v_input=100, v_latent=args.v_latent,
    )
    total_loss = (-log_prob_mean
                  + loss_mani_po * args.loss_w_po
                  + loss_mani_ne * args.loss_w_ne)
    total_loss.backward()
    clip_grad_value_(model.parameters(), 1.0)
    optimizer.step()
    return float(total_loss.item())


def run_epochs(model, loader, args, optimizer, epochs):
    model.train()
    for _epoch in range(epochs):
        epoch_loss = 0.0
        n_batch = 0
        for x_ori, x_aug, _label, _idx in loader:
            epoch_loss += train_step(model, x_ori, x_aug, args, optimizer)
            n_batch += 1
    return epoch_loss / max(1, n_batch)


def pretrain_with_ckpt(model, loader, args, optimizer, n_sensor):
    """Pretrain with resumable checkpoints (every `ckpt_interval` epochs)."""
    resume_ckpt = (args.save_ckpt + '.resume') if args.save_ckpt else None
    start_epoch = 0

    if resume_ckpt and os.path.exists(resume_ckpt):
        try:
            ck = torch.load(resume_ckpt, map_location=next(model.parameters()).device)
            model.load_state_dict(ck['model'])
            optimizer.load_state_dict(ck['optimizer'])
            start_epoch = int(ck['epoch'])
            print(f'[resume] pretrain from epoch {start_epoch} (of {args.pretrain_epochs})')
        except Exception as e:
            print(f'[resume] failed ({e}), restarting from scratch')

    print(f'[pretrain] epochs {start_epoch}->{args.pretrain_epochs} (mode=dynamic_only)')
    model.train()
    for epoch in range(start_epoch, args.pretrain_epochs):
        for x_ori, x_aug, _label, _idx in loader:
            train_step(model, x_ori, x_aug, args, optimizer)
        if resume_ckpt and ((epoch + 1) % args.ckpt_interval == 0
                            or (epoch + 1) == args.pretrain_epochs):
            torch.save({'model': model.state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'epoch': epoch + 1}, resume_ckpt)

    if args.save_ckpt:
        os.makedirs(os.path.dirname(args.save_ckpt) or '.', exist_ok=True)
        torch.save({'model': model.state_dict(), 'n_sensor': n_sensor}, args.save_ckpt)
        print(f'[saved checkpoint] {args.save_ckpt}')
    if resume_ckpt and os.path.exists(resume_ckpt):
        os.remove(resume_ckpt)


@torch.no_grad()
def score_loader(model, loader):
    device = next(model.parameters()).device
    model.eval()
    scores, labels = [], []
    for x_ori, _x_aug, label, _idx in loader:
        x = x_ori.to(device)
        _hid, log_prob, _h = model.test(x)
        scores.append((-log_prob).cpu().numpy())
        labels.append(label.numpy())
    return np.concatenate(scores), np.concatenate(labels)


@torch.no_grad()
def extract_stable_prior(model, train_loader, args):
    device = next(model.parameters()).device
    model.eval()
    graphs = []
    dyn_stds = []
    for x_ori, _x_aug, _label, _idx in train_loader:
        x = x_ori.to(device)
        A_d = model.dynamic_graph(x)
        graphs.append(A_d.cpu().numpy())
        if len(dyn_stds) < args.n_calib_windows:
            gs = []
            for _ in range(args.n_perturb):
                noise = torch.randn_like(x) * args.perturb_std
                gs.append(model.dynamic_graph(x + noise))
            U = torch.stack(gs, dim=0).std(dim=0).cpu().numpy()
            dyn_stds.append(U)

    G = np.concatenate(graphs, axis=0)
    stats = build_stable_graph(G, topk=args.topk, tau_s=None)
    tau_d = calibrate_tau_d(np.concatenate(dyn_stds, axis=0)) if dyn_stds else 1e-3
    return stats['stable_graph'], stats['edge_conf'], stats['tau_s'], tau_d


def main():
    args = parse_args()
    raw_mode = args.mode  # keep the raw ablation key (A1..A8) for file naming
    if args.mode in ABLATION_MODES:
        args.mode = ABLATION_MODES[args.mode]

    seed_everything(args.seed)

    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)

    train_loader, val_loader, test_loader, n_sensor = build_loaders(
        args.dataset, batch_size=args.batch_size, window_size=args.window_size,
        stride_size=args.stride_size, train_split=args.train_split,
        k=args.k, alpha=args.alpha, seed=args.seed, val_ratio=args.val_ratio)

    model = build_model(args, n_sensor, device, args.mode)

    optimizer = torch.optim.AdamW(
        [{'params': model.parameters(), 'weight_decay': args.weight_decay}],
        lr=args.lr, weight_decay=args.weight_decay)

    # ---- load or pretrain -------------------------------------------------
    if args.ckpt is not None and os.path.exists(args.ckpt):
        ck = torch.load(args.ckpt, map_location=device)
        model.load_state_dict(ck['model'])
        print(f'[loaded checkpoint] {args.ckpt}')
    else:
        # Pretraining always uses the raw dynamic graph.
        orig_mode = args.mode
        model.fusion_mode = 'dynamic_only'
        pretrain_with_ckpt(model, train_loader, args, optimizer, n_sensor)
        model.fusion_mode = orig_mode

    # ---- stable prior + finetune ------------------------------------------
    if args.finetune_epochs > 0:
        if args.mode != 'dynamic_only':
            print(f'[stable prior] extracting stable graph (mode={args.mode})')
            stable_graph, edge_conf, tau_s, tau_d = extract_stable_prior(
                model, train_loader, args)
            model.set_stable_prior(stable_graph, edge_conf, tau_d)
            print(f'  tau_s={tau_s:.5f} tau_d={tau_d:.5f}')

        print(f'[finetune] {args.finetune_epochs} epochs (mode={args.mode})')
        model.freeze_graph_generator()
        run_epochs(model, train_loader, args, optimizer, args.finetune_epochs)
    elif args.mode not in ('dynamic_only', 'stable_only') and args.finetune_epochs == 0:
        # No finetune requested but a stable prior is still needed for inference.
        stable_graph, edge_conf, tau_s, tau_d = extract_stable_prior(model, train_loader, args)
        model.set_stable_prior(stable_graph, edge_conf, tau_d)

    # ---- evaluate ---------------------------------------------------------
    model.eval()
    train_scores, train_labels = score_loader(model, train_loader)
    val_scores, val_labels = score_loader(model, val_loader)
    test_scores, test_labels = score_loader(model, test_loader)

    # threshold from validation scores
    normal_val = val_scores[val_labels == 0]
    threshold = float(np.percentile(normal_val, args.threshold_percentile)) if len(normal_val) else float('nan')

    test_metrics = compute_metrics(test_scores, test_labels, threshold=threshold)
    val_metrics = compute_metrics(val_scores, val_labels, threshold=threshold)

    result = {
        'dataset': args.dataset,
        'seed': args.seed,
        'mode': args.mode,
        'ablation': raw_mode,
        'n_sensor': n_sensor,
        'pretrain_epochs': args.pretrain_epochs,
        'finetune_epochs': args.finetune_epochs,
        'threshold': threshold,
        'test': test_metrics,
        'val': val_metrics,
    }

    os.makedirs(args.out_dir, exist_ok=True)
    name = f'{args.dataset}_seed{args.seed}_{raw_mode}'
    if args.tag:
        name += f'_{args.tag}'
    out_file = os.path.join(args.out_dir, name + '.json')
    with open(out_file, 'w') as f:
        json.dump(result, f, indent=2, default=float)

    print('[RESULT]', json.dumps(result, indent=2, default=float))
    print(f'[saved] {out_file}')


if __name__ == '__main__':
    main()
