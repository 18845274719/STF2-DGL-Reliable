"""Structure-reliability aware dynamic graph fusion.

Implements the long-term stable graph, edge-level confidence estimation and
reliability-adaptive fusion described in the Chapter-3 experiment plan.

    C^s_ij   = p_ij * exp(-sigma_ij / (tau_s + eps))                 (Eq. 1)
    C^d_ij,t = exp(-U_ij,t  / (tau_d + eps))                         (Eq. 2)
    alpha_ij,t = (C^s_ij + eta/2) / (C^s_ij + C^d_ij,t + eta)        (Eq. 3)
    A^f_ij,t   = alpha_ij,t * A^s_ij + (1 - alpha_ij,t) * A^d_ij,t   (Eq. 4)

All graph statistics are fixed before test time; only the dynamic graph and
its reliability are computed per window.
"""
import numpy as np
import torch
import torch.nn.functional as F


EPS = 1e-8


# ---------------------------------------------------------------------------
# Stable-graph statistics
# ---------------------------------------------------------------------------
def topk_sparsify_np(A, topk):
    """Keep the top-k entries per row of a (..., K, K) array, zero the rest.

    Does not renormalise (call `row_normalize_np` afterwards if needed).
    """
    topk = min(int(topk), A.shape[-1])
    # argsort descending by magnitude
    idx = np.argsort(-A, axis=-1)[..., :topk]
    mask = np.zeros_like(A)
    np.put_along_axis(mask, idx, 1.0, axis=-1)
    return A * mask


def row_normalize_np(A, add_self_loop=True):
    """Row-normalise a (..., K, K) adjacency, optionally adding self-loops."""
    if add_self_loop:
        I = np.eye(A.shape[-1], dtype=A.dtype)
        A = A + I
    denom = A.sum(axis=-1, keepdims=True) + EPS
    return A / denom


def build_stable_graph(graphs, topk=None, tau_s=None):
    """Compute the stable graph, edge confidences and scale parameter.

    Args:
        graphs: iterable/array of shape (T, K, K) — one adjacency matrix per
            normal training window (row-stochastic, non-negative).
        topk: int or None. If given, statistics (frequency p_ij, mean weight
            and std) are computed on the Top-k sparsified graphs; the mean
            weight of non-topk edges becomes 0.
        tau_s: explicit scale for Eq. 1; if None, uses the median of the
            non-zero edge stds.

    Returns:
        dict with:
            stable_graph: (K, K) mean adjacency
            edge_freq:    (K, K) Top-k neighbour frequency
            edge_std:     (K, K) per-edge std
            edge_conf:    (K, K) C^s
            tau_s:        scale parameter
    """
    G = np.asarray(graphs, dtype=float)
    if G.ndim != 3:
        raise ValueError(f'expected (T, K, K), got {G.shape}')
    T, K, _ = G.shape

    if topk is not None and topk < K:
        G_sp = topk_sparsify_np(G, topk)
        # re-normalise rows after sparsification so each window stays stochastic
        G_sp = row_normalize_np(G_sp, add_self_loop=False)
    else:
        G_sp = G

    mean_weight = G_sp.mean(axis=0)               # (K, K)
    edge_std = G_sp.std(axis=0)                   # (K, K)
    edge_freq = (G_sp > 1e-6).mean(axis=0)        # (K, K) top-k frequency

    if tau_s is None:
        nonzero_std = edge_std[edge_std > 1e-8]
        tau_s = float(np.median(nonzero_std)) if nonzero_std.size else 1e-3
    tau_s = max(float(tau_s), 1e-6)

    edge_conf = edge_freq * np.exp(-edge_std / (tau_s + EPS))

    return {
        'stable_graph': mean_weight,
        'edge_freq': edge_freq,
        'edge_std': edge_std,
        'edge_conf': edge_conf,
        'tau_s': tau_s,
    }


def calibrate_tau_d(dynamic_stds, fallback=1e-3):
    """Calibrate tau_d as the median of non-zero per-edge stds of the
    perturbation-induced dynamic graph over normal training windows."""
    s = np.asarray(dynamic_stds, dtype=float)
    nz = s[s > 1e-8]
    if nz.size == 0:
        return float(fallback)
    return max(float(np.median(nz)), 1e-6)


# ---------------------------------------------------------------------------
# Fusion
# ---------------------------------------------------------------------------
def fuse_graph(stable_graph, edge_conf, dyn_graph, dyn_conf, mode='edge_dual',
               eta=0.01, topk=None, add_self_loop=True, normalize=True):
    """Fuse the stable graph and the current dynamic graph.

    Args:
        stable_graph: (K, K) np/torch array.
        edge_conf:    (K, K) C^s.
        dyn_graph:    (N, K, K) current dynamic graph A^d.
        dyn_conf:     (N, K, K) current dynamic reliability C^d.
        mode: one of
            'dynamic_only'   -> A1 (baseline dynamic graph)
            'stable_only'    -> A2 (stable graph only)
            'fixed'          -> A3 (equal-weight fusion alpha=0.5)
            'global_drift'   -> A4 (single global alpha from graph drift)
            'node'           -> A5 (node-level reliability fusion)
            'stable_conf'    -> A6 (dynamic confidence set to const 0.5)
            'dyn_conf'       -> A7 (stable confidence set to const 0.5)
            'edge_dual'      -> A8 (full dual-confidence edge fusion)
        eta: smoothing parameter.
        topk: optional Top-k sparsification applied after fusion.
        add_self_loop: add self-loop before normalisation.
        normalize: row-normalise after fusion.

    Returns:
        (N, K, K) fused adjacency.
    """
    is_torch = torch.is_tensor(dyn_graph)
    if is_torch:
        A_s = stable_graph.to(dyn_graph.device).to(dyn_graph.dtype)
        C_s = edge_conf.to(dyn_graph.device).to(dyn_graph.dtype)
        A_d = dyn_graph
        C_d = dyn_conf
        zero = torch.zeros_like
        full = torch.full_like
        eye = torch.eye
        stack = torch.stack
    else:
        A_s = np.asarray(stable_graph, dtype=float)
        C_s = np.asarray(edge_conf, dtype=float)
        A_d = np.asarray(dyn_graph, dtype=float)
        C_d = np.asarray(dyn_conf, dtype=float)
        zero = np.zeros_like
        full = np.full_like
        eye = np.eye
        stack = np.stack

    N, K, _ = A_d.shape
    A_s_b = _broadcast(A_s, N, is_torch)
    C_s_b = _broadcast(C_s, N, is_torch)

    if mode == 'dynamic_only':
        A_f = A_d
    elif mode == 'stable_only':
        A_f = A_s_b
    elif mode == 'fixed':
        alpha = full(A_s_b, 0.5)
        A_f = alpha * A_s_b + (1 - alpha) * A_d
    elif mode == 'global_drift':
        # A4: a single global fusion weight from the drift between the
        # current graph and the stable graph.
        drift = _graph_dist(A_d, A_s_b)                     # (N,)
        drift = drift / (drift.mean() + EPS) if is_torch else drift / (drift.mean() + EPS)
        alpha = 1.0 / (1.0 + drift)                          # (N,)
        alpha = alpha.reshape(N, 1, 1)
        A_f = alpha * A_s_b + (1 - alpha) * A_d
    elif mode == 'node':
        # A5: aggregate edge confidences to node level (mean over row and
        # column), then combine the two endpoint confidences per edge.
        C_s_node = (C_s.sum(-1, keepdims=True) + C_s.sum(0, keepdims=True)) / (2 * K)
        C_d_node = (C_d.sum(-1, keepdims=True) + C_d.sum(0, keepdims=True)) / (2 * K)
        alpha = (C_s_node + eta / 2) / (C_s_node + C_d_node + eta)
        A_f = alpha * A_s_b + (1 - alpha) * A_d
    elif mode == 'stable_conf':
        C_d_c = full(C_d, 0.5)
        alpha = (C_s_b + eta / 2) / (C_s_b + C_d_c + eta)
        A_f = alpha * A_s_b + (1 - alpha) * A_d
    elif mode == 'dyn_conf':
        C_s_c = full(C_s_b, 0.5)
        alpha = (C_s_c + eta / 2) / (C_s_c + C_d + eta)
        A_f = alpha * A_s_b + (1 - alpha) * A_d
    elif mode == 'edge_dual':
        alpha = (C_s_b + eta / 2) / (C_s_b + C_d + eta)
        A_f = alpha * A_s_b + (1 - alpha) * A_d
    else:
        raise ValueError(f'unknown fusion mode {mode}')

    if mode not in ('dynamic_only', 'stable_only'):
        if topk is not None and topk < K:
            A_f = _topk_sparsify(A_f, topk, is_torch)
        if normalize:
            A_f = _row_normalize(A_f, add_self_loop=add_self_loop, is_torch=is_torch)

    return A_f


def _broadcast(mat, N, is_torch):
    if is_torch:
        return mat.unsqueeze(0).expand(N, -1, -1)
    return np.broadcast_to(mat, (N,) + mat.shape)


def _topk_sparsify(A, topk, is_torch):
    if is_torch:
        topk = min(int(topk), A.shape[-1])
        val, idx = A.topk(topk, dim=-1)
        mask = torch.zeros_like(A).scatter_(-1, idx, 1.0)
        return A * mask
    return topk_sparsify_np(A, topk)


def _row_normalize(A, add_self_loop, is_torch):
    if is_torch:
        if add_self_loop:
            A = A + torch.eye(A.shape[-1], device=A.device, dtype=A.dtype).unsqueeze(0)
        return A / (A.sum(-1, keepdim=True) + EPS)
    return row_normalize_np(A, add_self_loop=add_self_loop)


def _graph_dist(A_d, A_s):
    """Frobenius distance between each current graph and the stable graph."""
    if torch.is_tensor(A_d):
        diff = (A_d - A_s).reshape(A_d.shape[0], -1)
        return torch.norm(diff, p='fro', dim=1)
    diff = (A_d - A_s).reshape(A_d.shape[0], -1)
    return np.linalg.norm(diff, axis=1)
