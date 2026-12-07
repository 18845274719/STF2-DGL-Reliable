"""Extract the downloaded datasets and lay them out under STF2-DGL/Data/input.

The baseline loaders expect a specific layout:

    Data/input/PSM/test.csv, test_label.csv, train.csv
    Data/input/SWaT_Dataset_Attack_v0.csv
    Data/input/WADI_attackdata.csv, WADI_14days.csv
    Data/input/processed/{MSL,machine-X-Y}_test.pkl / _test_label.pkl

This script first extracts `data_download/datasets.zip` and prints its layout so
the exact mapping can be confirmed, then performs the copies it can do safely.
"""
import argparse
import os
import shutil
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ZIP = os.path.join(HERE, 'data_download', 'datasets.zip')
EXTRACT = os.path.join(HERE, 'data_download', 'extracted')
INPUT = os.path.join(HERE, 'STF2-DGL', 'Data', 'input')


def extract():
    os.makedirs(EXTRACT, exist_ok=True)
    with zipfile.ZipFile(ZIP) as z:
        z.extractall(EXTRACT)
    print('[extracted]', EXTRACT)


def tree(root, prefix=''):
    for name in sorted(os.listdir(root)):
        path = os.path.join(root, name)
        if os.path.isdir(path):
            print(prefix + name + '/')
            tree(path, prefix + '  ')
        else:
            print(prefix + name + f'  ({os.path.getsize(path)} B)')


def find_files(root, names):
    """Return {target_name: full_path} for the first file matching each name."""
    found = {}
    for dirpath, _dirs, files in os.walk(root):
        for f in files:
            base = os.path.basename(f).lower()
            for n in names:
                if n.lower() in base and n not in found:
                    found[n] = os.path.join(dirpath, f)
    return found


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--inspect_only', action='store_true',
                   help='extract and print layout without copying')
    args = p.parse_args()

    if not os.path.exists(ZIP):
        raise SystemExit(f'{ZIP} not found — run the download first')

    extract()
    print('\n=== extracted layout ===')
    tree(EXTRACT)

    if args.inspect_only:
        return

    os.makedirs(INPUT, exist_ok=True)
    os.makedirs(os.path.join(INPUT, 'PSM'), exist_ok=True)
    os.makedirs(os.path.join(INPUT, 'processed'), exist_ok=True)

    # PSM: test.csv / test_label.csv / train.csv
    found = find_files(EXTRACT, ['test_label.csv', 'train.csv'])
    print('\n=== PSM candidates ===', found)


if __name__ == '__main__':
    main()
