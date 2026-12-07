"""Aggregate per-run JSON results into mean +/- std tables across seeds."""
import argparse
import glob
import json
import os
from collections import defaultdict

METRICS = ['auroc', 'auprc', 'f1', 'precision', 'recall', 'far', 'pa_f1']
MODE_LABELS = {
    'dynamic_only': 'A1 (dynamic)',
    'stable_only': 'A2 (stable)',
    'fixed': 'A3 (fixed fusion)',
    'global_drift': 'A4 (global drift)',
    'node': 'A5 (node-level)',
    'stable_conf': 'A6 (stable conf)',
    'dyn_conf': 'A7 (dyn conf)',
    'edge_dual': 'A8 (dual conf)',
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out_dir', type=str, default='exp_results')
    p.add_argument('--datasets', nargs='+', default=None)
    p.add_argument('--metric', type=str, default='auroc')
    p.add_argument('--fmt', type=str, default='md', choices=['md', 'csv'])
    args = p.parse_args()

    files = glob.glob(os.path.join(args.out_dir, '*.json'))
    per = defaultdict(lambda: defaultdict(list))  # (dataset, mode) -> [values]

    for fp in files:
        with open(fp) as f:
            r = json.load(f)
        ds = r['dataset']
        mode = r['mode']
        val = r['test'].get(args.metric, float('nan'))
        if val is not None and val == val:  # not NaN
            per[(ds, mode)][args.metric].append(val)

    datasets = args.datasets or sorted({k[0] for k in per})
    modes = [m for m, _ in MODE_LABELS.items()]

    def cell(ds, mode):
        vals = per.get((ds, mode), {}).get(args.metric, [])
        if not vals:
            return '—'
        mean = sum(vals) / len(vals)
        if len(vals) > 1:
            std = (sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5
            return f'{mean:.1f}±{std:.1f}'
        return f'{mean:.1f}'

    if args.fmt == 'md':
        header = '| Dataset | ' + ' | '.join(MODE_LABELS[m] for m in modes) + ' |'
        print(header)
        print('|' + '---|' * (len(modes) + 1))
        for ds in datasets:
            row = f'| {ds} | ' + ' | '.join(cell(ds, m) for m in modes) + ' |'
            print(row)
    else:
        print(','.join(['dataset'] + modes))
        for ds in datasets:
            print(','.join([ds] + [cell(ds, m).replace('±', '+/-') for m in modes]))


if __name__ == '__main__':
    main()
