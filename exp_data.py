"""Data loading with a temporal train/validation split.

Reuses the baseline dataset loaders (which handle raw-file parsing, standard
scaling and windowing) and splits the normal training portion into a training
set and a held-out validation set (default 80% / 20%, windows never crossing
the split boundary). DataLoaders are rebuilt with num_workers=0 to avoid
Windows spawn issues.
"""
import torch
from torch.utils.data import Dataset, DataLoader

from Dataset import load_smd_smap_msl, loader_SWat, loader_WADI, loader_PSM


class SubsetWindowDataset(Dataset):
    """A view over a subset of window positions of a base dataset."""

    def __init__(self, base, indices):
        self.base = base
        self.indices = list(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        return self.base[self.indices[i]]


def split_train_val(dataset, val_ratio=0.2):
    """Temporally split a dataset into train/val by window position.

    The base dataset's windows are ordered by time, so a positional split is a
    temporal split and never lets a window cross the boundary.
    """
    n = len(dataset)
    n_val = max(1, int(round(n * val_ratio)))
    n_train = n - n_val
    train_idx = list(range(0, n_train))
    val_idx = list(range(n_train, n))
    return SubsetWindowDataset(dataset, train_idx), SubsetWindowDataset(dataset, val_idx)


def _loader(name, batch_size, window_size, stride_size, train_split, k, alpha, seed):
    if name == 'SWaT':
        return loader_SWat(batch_size, window_size, stride_size, train_split,
                           k=k, alpha=alpha, seed=seed)
    if name == 'Wadi':
        return loader_WADI(batch_size, window_size, stride_size, train_split,
                           k=k, alpha=alpha, seed=seed)
    if name == 'PSM':
        return loader_PSM(name, batch_size, window_size, stride_size, train_split,
                          k=k, alpha=alpha, seed=seed)
    if name == 'MSL' or str(name).startswith('machine'):
        return load_smd_smap_msl(name, batch_size, window_size, stride_size,
                                 train_split, k=k, alpha=alpha, seed=seed)
    raise ValueError(f'unknown dataset {name}')


def build_loaders(name, batch_size=64, window_size=60, stride_size=1,
                  train_split=0.8, k=10, alpha=0.5, seed=42, val_ratio=0.2):
    """Return (train_loader, val_loader, test_loader, n_sensor)."""
    train_loader, test_loader, n_sensor = _loader(
        name, batch_size, window_size, stride_size, train_split, k, alpha, seed)

    base_ds = train_loader.dataset
    train_ds, val_ds = split_train_val(base_ds, val_ratio)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=0, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=0)
    test_loader = DataLoader(test_loader.dataset, batch_size=batch_size,
                             shuffle=False, num_workers=0)
    return train_loader, val_loader, test_loader, n_sensor


def iter_windows(loader):
    """Yield (x_ori, label) for every window in a loader (shuffle=False)."""
    for x_ori, _x_aug, label, _idx in loader:
        yield x_ori, label
