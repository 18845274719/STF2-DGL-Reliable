"""Build STF2-DGL-style processed pkl files from the telemanom (SMAP/MSL) data.

The STF2-DGL / MTGFlow / GANF lineage labels the 55-channel SMAP data as "MSL"
(a known historical mislabeling). The code expects:
    Data/input/processed/MSL_test.pkl        -> array reshapeable to (-1, 55)
    Data/input/processed/MSL_test_label.pkl  -> binary labels

The loaders use only the "test" file (split 80/20 internally), so we build a
single test matrix by aligning the 55 SMAP channels to their common minimum
length and deriving point labels from labeled_anomalies.csv (a point is
anomalous if any channel is anomalous there).
"""
import ast
import os
import pickle

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, 'data_download', 'telemanom')
DST = os.path.join(HERE, 'STF2-DGL', 'Data', 'input', 'processed')


def parse_sequences(s):
    if not isinstance(s, str) or s in ('[]', ''):
        return []
    return ast.literal_eval(s)


def build(dataset_name='MSL', spacecraft='SMAP'):
    lab = pd.read_csv(os.path.join(SRC, 'labeled_anomalies.csv'))
    chans = lab[lab.spacecraft == spacecraft]['chan_id'].tolist()

    # load all test channels
    series = {}
    lens = []
    for c in chans:
        p = os.path.join(SRC, 'data', 'test', f'{c}.parquet')
        df = pd.read_parquet(p)
        v = df['value'].to_numpy(dtype=np.float32)
        series[c] = v
        lens.append(len(v))

    min_len = min(lens)
    print(f'{dataset_name}: {len(chans)} channels, min test length {min_len}')

    # align to min length and stack
    order = chans  # deterministic channel order
    X = np.stack([series[c][:min_len] for c in order], axis=1)  # (T, K)

    # point labels: OR across channel anomaly sequences
    y = np.zeros(min_len, dtype=int)
    for c in order:
        row = lab[lab.chan_id == c].iloc[0]
        for (s, e) in parse_sequences(row['anomaly_sequences']):
            # anomaly sequence indices refer to the test values of that channel
            lo, hi = max(0, int(s)), min(min_len, int(e) + 1)
            y[lo:hi] = 1

    os.makedirs(DST, exist_ok=True)
    with open(os.path.join(DST, f'{dataset_name}_test.pkl'), 'wb') as f:
        pickle.dump(X, f)
    with open(os.path.join(DST, f'{dataset_name}_test_label.pkl'), 'wb') as f:
        pickle.dump(y, f)

    print(f'saved {dataset_name}_test.pkl {X.shape}, label anomaly ratio {y.mean():.4f}')
    print('channels order:', order)


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--name', default='MSL')
    p.add_argument('--spacecraft', default='SMAP', choices=['SMAP', 'MSL'])
    args = p.parse_args()
    build(args.name, args.spacecraft)
