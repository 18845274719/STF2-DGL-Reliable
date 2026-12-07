"""Download the remaining 25 SMD machines and preprocess into the baseline's
processed-pkl format (test.pkl + test_label.pkl), matching the 3 machines
already present.
"""
import os
import pickle
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DST = os.path.join(HERE, 'STF2-DGL', 'Data', 'input', 'processed')
BASE = 'https://gh-proxy.com/https://raw.githubusercontent.com/NetManAIOps/OmniAnomaly/master/ServerMachineDataset'

HAVE = {'machine-1-1', 'machine-2-1', 'machine-3-1'}
ALL = []
for g, n in [(1, 8), (2, 9), (3, 11)]:
    ALL += [f'machine-{g}-{i}' for i in range(1, n + 1)]
TODO = [m for m in ALL if m not in HAVE]
print(f'total {len(ALL)}, already have {len(HAVE)}, to download {len(TODO)}')

os.makedirs(DST, exist_ok=True)


def download(url, out):
    if os.path.exists(out) and os.path.getsize(out) > 1000:
        return True
    r = subprocess.run(['curl', '-sL', '--retry', '8', '--retry-delay', '3',
                        '--max-time', '600', url, '-o', out], capture_output=True)
    return os.path.exists(out) and os.path.getsize(out) > 1000


def fetch(m):
    files = {}
    for cat in ['test', 'test_label']:
        url = f'{BASE}/{cat}/{m}.txt'
        out = os.path.join(DST, f'_{m}_{cat}.txt')
        if download(url, out):
            files[cat] = out
    return m, files


def preprocess(m, files):
    test = np.genfromtxt(files['test'], delimiter=',', dtype=np.float32)
    label = np.genfromtxt(files['test_label'], delimiter=',', dtype=np.int32)
    with open(os.path.join(DST, f'{m}_test.pkl'), 'wb') as f:
        pickle.dump(test, f)
    with open(os.path.join(DST, f'{m}_test_label.pkl'), 'wb') as f:
        pickle.dump(label, f)
    # clean up temp txt
    for p in files.values():
        os.remove(p)
    return m, test.shape, float(label.mean())


def main():
    done = 0
    with ThreadPoolExecutor(max_workers=6) as ex:
        futures = [ex.submit(fetch, m) for m in TODO]
        for fut in futures:
            m, files = fut.result()
            if 'test' not in files or 'test_label' not in files:
                print(f'[FAIL] {m} download incomplete')
                continue
            m, shape, anom = preprocess(m, files)
            done += 1
            print(f'[{done}/{len(TODO)}] {m} {shape} anom={anom:.4f}', flush=True)
    print(f'DONE, processed {done} machines')


if __name__ == '__main__':
    main()
