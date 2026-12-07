"""STF²-DGL extended with structure-reliability-aware graph fusion.

Subclasses the baseline ``MTGFLOWZL`` and replaces the raw dynamic graph
with a reliability-fused graph:

    A^f = alpha * A^s + (1 - alpha) * A^d

where A^s is the long-term stable graph and A^d the current dynamic graph.
The fusion weight alpha is derived from edge-level confidence estimates
(see models/reliability.py).
"""
import torch
import torch.nn as nn

from models.MTGFLOW import MTGFLOWZL
from models.reliability import fuse_graph

EPS = 1e-8

# fusion modes that require the dynamic reliability C^d to be computed
_MODES_NEEDING_DYN_CONF = {'node', 'dyn_conf', 'edge_dual'}


class STF2DGLReliability(MTGFLOWZL):
    def __init__(self, device, args, n_blocks, input_size, hidden_size, n_hidden,
                 window_size, n_sensor, dropout=0.0, model="MAF", batch_norm=False,
                 fusion_mode='dynamic_only', topk=None, eta=0.01,
                 n_perturb=3, perturb_std=0.02):
        super().__init__(device, args, n_blocks, input_size, hidden_size, n_hidden,
                         window_size, n_sensor, dropout=dropout, model=model,
                         batch_norm=batch_norm)

        self.fusion_mode = fusion_mode
        self.topk = topk
        self.eta = eta
        self.n_perturb = n_perturb
        self.perturb_std = perturb_std

        # stable prior (set via set_stable_prior before finetune/inference)
        self.register_buffer('stable_graph', None, persistent=False)
        self.register_buffer('edge_conf', None, persistent=False)
        self.tau_d = 1e-3

    # ------------------------------------------------------------------
    # Stable prior
    # ------------------------------------------------------------------
    def set_stable_prior(self, stable_graph, edge_conf, tau_d=None):
        self.stable_graph = torch.as_tensor(stable_graph, dtype=torch.float32)
        self.edge_conf = torch.as_tensor(edge_conf, dtype=torch.float32)
        if tau_d is not None:
            self.tau_d = float(tau_d)

    def _has_stable_prior(self):
        return self.stable_graph is not None and self.stable_graph.numel() > 0

    # ------------------------------------------------------------------
    # Dynamic graph generation (ADGG + attention)
    # ------------------------------------------------------------------
    def dynamic_graph(self, x):
        """Run only the dynamic-graph generation path and return A^d (N,K,K)."""
        if x.shape[3] != 1:
            x = x.permute(0, 3, 1, 2)
            x = self.conv_layer(x)
            x = x.permute(0, 2, 3, 1)
        graph_structure = self.MGAT(x)
        graph_structure = graph_structure.permute(0, 2, 1)
        graph, _ = self.attention(graph_structure)
        return graph

    def dynamic_reliability(self, x):
        """Estimate per-edge dynamic reliability C^d by perturbing the input.

        The unperturbed window's graph is returned for actual fusion; the
        reliability is the std of edge weights across ``n_perturb`` perturbed
        copies.
        """
        A_d = self.dynamic_graph(x)
        if self.n_perturb <= 0:
            return A_d, torch.ones_like(A_d)

        graphs = []
        with torch.no_grad():
            for _ in range(self.n_perturb):
                noise = torch.randn_like(x) * self.perturb_std
                graphs.append(self.dynamic_graph(x + noise))
        g_stack = torch.stack(graphs, dim=0)          # (P, N, K, K)
        U = g_stack.std(dim=0)                        # (N, K, K)
        C_d = torch.exp(-U / (self.tau_d + EPS))
        return A_d, C_d

    def compute_fused_graph(self, x):
        """Return the fused graph used in place of the raw dynamic graph."""
        N = x.shape[0]

        if self.fusion_mode == 'dynamic_only':
            A_f = self.dynamic_graph(x)
            self.graph = A_f
            return A_f

        if not self._has_stable_prior():
            # No prior available yet: fall back to the dynamic graph.
            A_f = self.dynamic_graph(x)
            self.graph = A_f
            return A_f

        if self.fusion_mode == 'stable_only':
            A_f = self.stable_graph.unsqueeze(0).expand(N, -1, -1).to(x.device)
            self.graph = A_f
            return A_f

        # Modes that need the dynamic graph and, for some, its reliability.
        if self.fusion_mode in _MODES_NEEDING_DYN_CONF:
            A_d, C_d = self.dynamic_reliability(x)
        else:
            A_d = self.dynamic_graph(x)
            C_d = torch.ones_like(A_d)  # placeholder (unused by these modes)

        A_f = fuse_graph(
            self.stable_graph, self.edge_conf, A_d, C_d,
            mode=self.fusion_mode, eta=self.eta, topk=self.topk,
            add_self_loop=True, normalize=True,
        )
        self.graph = A_f
        return A_f

    # ------------------------------------------------------------------
    # Override test()
    # ------------------------------------------------------------------
    def test(self, x):
        if x.shape[3] != 1:
            x = x.permute(0, 3, 1, 2)
            x = self.conv_layer(x)
            x = x.permute(0, 2, 3, 1)
        full_shape = x.shape

        graph = self.compute_fused_graph(x)
        self.graph = graph

        x = x.reshape((x.shape[0] * x.shape[1], x.shape[2], x.shape[3]))
        h, _ = self.rnn(x)
        h = h.reshape((full_shape[0], full_shape[1], h.shape[1], h.shape[2]))

        h_gcn = self.gcn(h, graph)

        batch_size, n_nodes, seq_len, hidden_dim = h_gcn.shape
        gru_in = h_gcn.transpose(1, 2).reshape(batch_size * seq_len, n_nodes, hidden_dim)
        gru_out, _ = self.gru(gru_in)
        gru_out = self.gru_transform(gru_out)
        h_gcn = gru_out.reshape(batch_size, seq_len, n_nodes, hidden_dim).transpose(1, 2)

        shape_hgcn = h_gcn.shape
        h_gcn = self.gcn_mlp(x.reshape((shape_hgcn[0], -1))).reshape(*shape_hgcn) + h_gcn
        h_gcn_for_ann = h_gcn.reshape(full_shape[0], -1)

        h_gcn_reshape = h_gcn.reshape((-1, h_gcn.shape[3]))
        x = x.reshape((-1, full_shape[3]))

        log_prob = self.nf.log_prob(x, full_shape[1], full_shape[2], h_gcn_reshape)
        log_prob = log_prob.reshape([full_shape[0], -1]).mean(dim=1)
        graph_enhanced_log_prob = self.enhance_log_prob_with_graph(log_prob, graph)

        return self.ann(h_gcn_for_ann), graph_enhanced_log_prob, h_gcn

    def freeze_graph_generator(self):
        """Freeze the full graph-generation path (ADGG + attention)."""
        for p in self.MGAT.parameters():
            p.requires_grad = False
        for p in self.attention.parameters():
            p.requires_grad = False
        for p in self.conv_layer.parameters():
            p.requires_grad = False

    def unfreeze_graph_generator(self):
        for p in self.MGAT.parameters():
            p.requires_grad = True
        for p in self.attention.parameters():
            p.requires_grad = True
        for p in self.conv_layer.parameters():
            p.requires_grad = True
