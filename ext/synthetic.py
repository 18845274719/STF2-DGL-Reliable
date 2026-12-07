"""Synthetic data for the mechanism / extension experiments.

1. Normal operating-mode switching: a VAR system with three distinct normal
   dependency matrices; the training data covers all three modes, the test
   contains an independent switching sequence and anomalous coupling changes
   (§5 正常工况切换).

2. Variable relation anomalies injected into real segments (§5 变量关系异常):
   time-shift, local reorder, correlation reversal, and normal-segment
   replacement, plus amplitude anomalies as a complement.
"""
import numpy as np


# ---------------------------------------------------------------------------
# VAR system with multiple normal regimes
# ---------------------------------------------------------------------------
def make_var_regime(n_vars, seed, sparsity=0.4, strength=0.5):
    """Build a stable VAR(1) transition matrix A (n_vars, n_vars)."""
    rng = np.random.default_rng(seed)
    A = rng.normal(0, strength, size=(n_vars, n_vars))
    mask = rng.uniform(0, 1, size=(n_vars, n_vars)) < sparsity
    A = A * mask
    # shrink spectral radius below 1 for stationarity
    rho = max(abs(np.linalg.eigvals(A)))
    if rho > 0.9:
        A = A * (0.9 / rho)
    return A


def generate_var_series(A, length, seed, noise=0.1):
    """Generate a multivariate VAR(1) series x_t = A x_{t-1} + eps."""
    rng = np.random.default_rng(seed)
    n_vars = A.shape[0]
    x = np.zeros((length, n_vars))
    for t in range(1, length):
        x[t] = A @ x[t - 1] + rng.normal(0, noise, size=n_vars)
    return x


def generate_regime_data(n_vars=10, n_train_per_mode=5000, n_test=4000,
                         seed=0, switch_interval=200, noise=0.1):
    """Generate the normal-mode-switching benchmark.

    Returns dict with train (covers 3 normal modes), test (switching sequence
    with injected anomalous coupling changes), and labels.
    """
    A1 = make_var_regime(n_vars, seed=seed + 1)
    A2 = make_var_regime(n_vars, seed=seed + 2)
    A3 = make_var_regime(n_vars, seed=seed + 3)
    A_anom = make_var_regime(n_vars, seed=seed + 4, strength=0.9)  # anomalous coupling

    rng = np.random.default_rng(seed)

    def block(A, length, start_seed):
        return generate_var_series(A, length, seed=start_seed, noise=noise)

    # training: three normal modes
    train = np.concatenate([
        block(A1, n_train_per_mode, seed=1000),
        block(A2, n_train_per_mode, seed=2000),
        block(A3, n_train_per_mode, seed=3000),
    ], axis=0)

    # test: switch through the three normal modes, then an anomalous segment
    seg = n_test // 4
    test_parts = []
    labels = np.zeros(n_test, dtype=int)
    test_parts.append(block(A1, seg, seed=4000))
    test_parts.append(block(A2, seg, seed=5000))
    test_parts.append(block(A3, seg, seed=6000))
    # anomalous coupling change in the last segment
    test_parts.append(block(A_anom, n_test - 3 * seg, seed=7000))
    labels[3 * seg:] = 1
    test = np.concatenate(test_parts, axis=0)

    return {
        'train': train, 'test': test, 'labels': labels,
        'regimes': [A1, A2, A3], 'anom_regime': A_anom,
        'switch_interval': switch_interval,
    }


# ---------------------------------------------------------------------------
# Relation-anomaly injection
# ---------------------------------------------------------------------------
def inject_relation_anomaly(segment, kind, shift=1, reorder_span=5,
                            reversal_frac=0.5, affected_ratio=0.2, seed=0):
    """Apply a relation anomaly to a (T, D) segment.

    Returns a modified copy. The affected variables are a contiguous block
    (so that inter-variable relations are disturbed), while marginal
    distributions are preserved as far as possible.
    """
    rng = np.random.default_rng(seed)
    T, D = segment.shape
    out = segment.copy()
    n_aff = max(1, int(D * affected_ratio))
    aff = np.arange(n_aff)  # first n_aff variables are affected

    if kind == 'time_shift':
        for d in aff:
            s = shift
            out[:, d] = np.roll(segment[:, d], s)
            out[:max(0, s), d] = segment[0, d]
    elif kind == 'local_reorder':
        for i in range(0, T - reorder_span + 1, reorder_span):
            perm = rng.permutation(reorder_span)
            for d in aff:
                out[i:i + reorder_span, d] = segment[i:i + reorder_span, d][perm]
    elif kind == 'reversal':
        # reverse a randomly placed window within each affected variable
        w = max(5, int(T * reversal_frac))
        start = rng.integers(0, T - w)
        for d in aff:
            out[start:start + w, d] = segment[start:start + w, d][::-1]
    elif kind == 'segment_replace':
        # replace a normal segment with another normal segment of same marginals
        w = max(5, int(T * reversal_frac))
        src = rng.integers(0, T - w)
        dst = rng.integers(0, T - w)
        for d in aff:
            out[dst:dst + w, d] = segment[src:src + w, d]
    elif kind == 'amplitude':
        scale = rng.uniform(2.0, 4.0, size=n_aff)
        out[:, aff] = segment[:, aff] * scale
    else:
        raise ValueError(f'unknown relation anomaly kind {kind}')
    return out


def inject_into_dataset(data, labels, anomaly_ratio=0.05, kinds=None,
                        affected_ratio=0.2, seed=0):
    """Turn random normal segments of `data` into relation anomalies.

    Returns (new_data, new_labels, injection_mask).
    """
    rng = np.random.default_rng(seed)
    kinds = kinds or ['time_shift', 'local_reorder', 'reversal', 'segment_replace']
    new_data = data.copy()
    new_labels = labels.copy()

    # pick random normal windows to corrupt
    norm_pos = np.where(labels == 0)[0]
    n_inject = max(1, int(len(norm_pos) * anomaly_ratio))
    chosen = rng.choice(norm_pos, size=n_inject, replace=False)

    for pos in chosen:
        seg = data[pos:pos + 1]
        kind = kinds[rng.integers(0, len(kinds))]
        new_data[pos:pos + 1] = inject_relation_anomaly(
            seg, kind, affected_ratio=affected_ratio, seed=int(rng.integers(0, 1 << 30)))
        new_labels[pos:pos + 1] = 1

    return new_data, new_labels
