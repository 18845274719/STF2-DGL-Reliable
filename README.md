# 结构可靠性感知动态图异常检测（第三章）

针对窗口级动态图易受局部噪声与偶然相关影响的问题，在 **STF²-DGL** 基线上引入
**长期稳定图、边级置信度估计与可靠性自适应融合**，通过不同连接边的差异化权重分配，
提高变量关系建模的稳定性。

- 异常判别仅使用 Flow 负对数似然；保留 TFE、GCN、GRU、GEF 与 Normalizing Flow 主干。
- 数据集：SWaT、WADI、PSM、MSL、SMD（28 台机器）。

## 模型改进（核心公式）

```
C^s_ij     = p_ij · exp(-σ_ij / (τ_s + ε))               # 长期稳定边置信度
C^d_ij,t   = exp(-U_ij,t / (τ_d + ε))                     # 当前动态图可靠性
α_ij,t     = (C^s_ij + η/2) / (C^s_ij + C^d_ij,t + η)     # 边级融合比例
A^f_ij,t   = α_ij,t·A^s_ij + (1 - α_ij,t)·A^d_ij,t        # 融合邻接矩阵
```

融合后 Top-k 稀疏化、加自环、行归一化，再输入 GCN。

## 目录结构

```
├── main.py                  # 基线入口（STF²-DGL 原版）
├── run_exp.py               # 实验运行器：预训练 → 稳定先验 → 冻结 → 微调 → 评测
├── run_all.py               # 网格编排（数据集 × 种子 × 消融）
├── run_baselines.py         # 对比基线（MTGFlow）
├── run_sensitivity.py       # 参数敏感性（扰动强度等）
├── exp_data.py              # 数据加载（含 train/val 划分）
├── models/
│   ├── MTGFLOW.py           # STF²-DGL 基线模型
│   ├── reliability.py       # 稳定图 / 置信度 / 融合（Eq.1-4）
│   ├── stf2dgl_reliability.py  # 可靠性融合模型（基线子类）
│   └── ...                  # 基线其余模型
├── Dataset/                 # 数据集加载器
├── utils/metrics.py         # AUROC/AUPRC/F1/PA-F1 等指标
├── ext/                     # 扩展实验（VAR 工况切换、关系异常、鲁棒性、效率）
├── scripts/                 # 数据下载/预处理/报告生成脚本
├── docs/                    # 实验方案、实验结果报告
└── run_formal.sh            # 正式规模实验启动脚本
```

## 消融配置（A0–A8）

| 组 | 模式 | 含义 |
|---|---|---|
| A0 | `dynamic_only` | 基线（预训练） |
| A1 | `dynamic_only` + 微调 | 动态图（等预算微调对照） |
| A2 | `stable_only` | 仅长期稳定图 |
| A3 | `fixed` | 稳定图与动态图固定（等权）融合 |
| A4 | `global_drift` | 基于全局漂移的图融合 |
| A5 | `node` | 节点级可靠性融合 |
| A6 | `stable_conf` | 仅稳定边置信度参与边级融合 |
| A7 | `dyn_conf` | 仅动态边可靠性参与边级融合 |
| A8 | `edge_dual` | 双置信度边级融合（完整方法） |

## 快速开始

```bash
# 1. 准备数据（见 scripts/prepare_data.py 等）到 Data/input/
# 2. 预训练（单数据集单种子）
python run_exp.py --dataset PSM --seed 42 --mode dynamic_only \
    --finetune_epochs 0 --pretrain_epochs 100 \
    --save_ckpt checkpoint/PSM_seed42_pretrain.pth

# 3. 跑一个消融变体（A8 完整方法）
python run_exp.py --dataset PSM --seed 42 --mode A8 \
    --finetune_epochs 30 --ckpt checkpoint/PSM_seed42_pretrain.pth

# 4. 正式规模网格（5 种子 × 全数据集）
bash run_formal.sh
```

断点续跑：预训练每 10 轮保存一次中间 checkpoint（`*.pth.resume`），重启自动续；
已完成的结果 `run_all.py` 会跳过不重跑。

## 环境

- PyTorch 2.12 + CUDA（本机 GTX 1650 4GB）
- Python 3.10、numpy、scikit-learn、pandas、pynndescent、openpyxl、matplotlib

## 基线

STF²-DGL: *Spatio-temporal Fusion Flow with Dynamic Graph Learning for
Unsupervised Multivariate Time Series Anomaly Detection* (Neurocomputing 2026).
原仓库：https://github.com/SYLan2019/STF2-DGL
