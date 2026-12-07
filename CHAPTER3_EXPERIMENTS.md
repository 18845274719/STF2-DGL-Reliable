# Chapter 3 — Structure-Reliability-Aware Dynamic Graph Experiments

Implementation of the Chapter-3 experiment plan (结构可靠性感知动态图) built on
top of the **STF²-DGL** baseline (Neurocomputing 2026, `github.com/SYLan2019/STF2-DGL`).

## What was added

| File | Purpose |
|------|---------|
| `models/reliability.py` | Stable-graph statistics (Eq. 1), dynamic reliability (Eq. 2) and edge-level fusion (Eq. 3–4). |
| `models/stf2dgl_reliability.py` | `STF2DGLReliability`, a subclass of the baseline that replaces the raw dynamic graph with the reliability-fused graph; adds `dynamic_graph`, `dynamic_reliability`, `compute_fused_graph`, `set_stable_prior`, `freeze_graph_generator`. |
| `exp_data.py` | Reuses the baseline loaders and adds a temporal 80/20 train/validation split (windows never cross the split boundary). |
| `run_exp.py` | Experiment runner: pretrain → build stable prior → freeze graph generator → finetune → evaluate. Anomaly score = Flow negative log-likelihood; threshold = 99% quantile of validation scores. |
| `run_all.py` | Orchestrates the (dataset × seed × ablation) grid. |
| `aggregate_results.py` | Aggregates per-run JSON into mean±std tables. |
| `utils/metrics.py` | AUROC, AUPRC, raw F1 / Precision / Recall / FAR, point-adjusted F1. |

## Ablation variants (fusion modes)

| Group | Mode | Meaning |
|-------|------|---------|
| A1 | `dynamic_only` | Original dynamic graph (equal-budget finetune control when finetune_epochs>0). |
| A2 | `stable_only` | Long-term stable graph only. |
| A3 | `fixed` | Stable + dynamic equal-weight fusion (α=0.5). |
| A4 | `global_drift` | Global (scalar) drift-based fusion. |
| A5 | `node` | Node-level reliability fusion. |
| A6 | `stable_conf` | Only stable edge confidence (C^d set to 0.5). |
| A7 | `dyn_conf` | Only dynamic edge reliability (C^s set to 0.5). |
| A8 | `edge_dual` | Full dual-confidence edge-level fusion. |

## Method equations

```
C^s_ij     = p_ij · exp(-σ_ij / (τ_s + ε))               (stable edge confidence)
C^d_ij,t   = exp(-U_ij,t / (τ_d + ε))                     (dynamic edge reliability)
α_ij,t     = (C^s_ij + η/2) / (C^s_ij + C^d_ij,t + η)     (fusion weight)
A^f_ij,t   = α_ij,t·A^s_ij + (1 - α_ij,t)·A^d_ij,t        (fused adjacency)
```

After fusion the graph is Top-k sparsified (if `--topk` given), given self-loops
and row-normalised before the GCN.

## How to run

```bash
# 1) prepare data into Data/input (see prepare_data.py)

# 2) pretrain the baseline once per (dataset, seed)
python run_exp.py --dataset PSM --seed 42 --mode dynamic_only \
    --finetune_epochs 0 --pretrain_epochs 100 \
    --save_ckpt checkpoint/PSM_seed42_pretrain.pth

# 3) run one ablation variant (A8 = full method)
python run_exp.py --dataset PSM --seed 42 --mode edge_dual \
    --finetune_epochs 30 --ckpt checkpoint/PSM_seed42_pretrain.pth

# 4) run the whole grid
python run_all.py --datasets PSM --seeds 42 52 62 72 82

# 5) aggregate
python aggregate_results.py --out_dir exp_results --metric auroc
```

## Default hyperparameters

Follow the plan (§4.1): window 60 / stride 1, pretrain 100 / finetune 30 epochs,
Adam, lr 2e-3 (baseline) with weight decay 5e-4, `hidden_size=32` (hard-coded in
the baseline `gcn_mlp`), `n_perturb=3`, `perturb_std=0.02`, `η=0.01`,
`Top-k` tunable (`--topk`, default None = keep dense), threshold 99%, seeds
42/52/62/72/82.

> Note: the baseline hard-codes `hidden_size=32` inside `gcn_mlp`/`ann`; the
> plan's candidate value of 64 would require changing those layers. We keep 32
> for faithful reproduction.

## Evaluation metrics

AUROC, AUPRC, raw F1 / Precision / Recall / FAR at the 99%-quantile threshold,
and point-adjusted F1 (PA-F1) at the window level.
