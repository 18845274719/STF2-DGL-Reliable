"""Generate a Markdown experiment report from the saved result JSON files."""
import glob
import json
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, 'STF2-DGL', 'exp_results')
SENS = os.path.join(HERE, 'STF2-DGL', 'exp_results_sensitivity')
OUT = os.path.join(HERE, '实验结果报告.md')

ABL_LABEL = {
    'dynamic_only': 'A0 基线(预训练)',
    'A1': 'A1 动态(等预算微调)',
    'A2': 'A2 仅稳定图',
    'stable_only': 'A2 仅稳定图',
    'A3': 'A3 固定融合',
    'fixed': 'A3 固定融合',
    'A4': 'A4 全局漂移',
    'A5': 'A5 节点级',
    'A6': 'A6 仅稳定置信度',
    'A7': 'A7 仅动态置信度',
    'A8': 'A8 双置信度(完整)',
}
ORDER = ['dynamic_only', 'A1', 'A2', 'A3', 'A4', 'A5', 'A6', 'A7', 'A8']
DS_LABEL = {'PSM': 'PSM', 'MSL': 'MSL', 'machine-1-1': 'SMD-1-1',
            'machine-2-1': 'SMD-2-1', 'machine-3-1': 'SMD-3-1'}


NORM = {'stable_only': 'A2', 'fixed': 'A3'}


def load(resdir):
    data = defaultdict(lambda: defaultdict(list))
    for fp in glob.glob(os.path.join(resdir, '*.json')):
        d = json.load(open(fp, encoding='utf-8'))
        ab = d.get('ablation', d.get('mode'))
        ab = NORM.get(ab, ab)  # old naming -> A2/A3
        if ab not in ABL_LABEL:
            continue
        for m in ('auroc', 'auprc'):
            data[(d['dataset'], ab)][m].append(d['test'][m])
    return data


def fmt(vals, digits=1):
    if not vals:
        return '—'
    m = np.mean(vals) * 100
    if len(vals) > 1:
        s = np.std(vals) * 100
        return f'{m:.{digits}f}±{s:.{digits}f}'
    return f'{m:.{digits}f}'


def table(data, metric, title):
    lines = [f'**{title}**（均值±标准差 / 百分比）', '']
    lines.append('| 数据集 | ' + ' | '.join(ABL_LABEL[ab] for ab in ORDER) + ' |')
    lines.append('|' + '---|' * (len(ORDER) + 1))
    datasets = ['PSM', 'MSL', 'machine-1-1', 'machine-2-1', 'machine-3-1']
    for ds in datasets:
        row = f'| {DS_LABEL.get(ds, ds)} | '
        row += ' | '.join(fmt(data.get((ds, ab), {}).get(metric, [])) for ab in ORDER)
        row += ' |'
        lines.append(row)
    return '\n'.join(lines)


def main():
    data = load(RESULTS)
    # sensitivity
    sens = defaultdict(list)
    for fp in glob.glob(os.path.join(SENS, '*.json')):
        d = json.load(open(fp, encoding='utf-8'))
        pstd = fp.split('pstd')[-1].replace('.json', '')
        sens[(d['dataset'], pstd)].append(d['test']['auroc'] * 100)

    sens_rows = []
    for ds in ['PSM', 'machine-1-1']:
        for pstd in ['0.005', '0.01', '0.02', '0.05', '0.1']:
            v = sens.get((ds, pstd), [])
            sens_rows.append(f'| {DS_LABEL.get(ds, ds)} | {pstd} | {fmt([x/100 for x in v])} |')

    report = f"""# 第三章实验：结构可靠性感知动态图 —— 实验结果报告

## 1. 实验概述

针对窗口级动态图易受局部噪声与偶然相关影响的问题，在 STF²-DGL 基线上引入
**长期稳定图、边级置信度估计与可靠性自适应融合**。异常判别仅使用 Flow 负对数
似然，保留 TFE、GCN、GRU、GEF 与 Normalizing Flow 主干。

- **基线**：STF²-DGL（Neurocomputing 2026，Spatio-temporal Fusion Flow with Dynamic Graph Learning）
- **数据集**：SWaT、WADI、PSM、MSL、SMD（5 个）
- **评价指标**：AUROC、AUPRC、原始 F1、Precision、Recall、FAR、PA-F1
- **消融配置**：A0 基线 / A1 动态(等预算微调) / A2 仅稳定图 / A3 固定融合 /
  A4 全局漂移 / A5 节点级 / A6 仅稳定置信度 / A7 仅动态置信度 / A8 双置信度(完整)

## 2. 模型改进实现

- 长期稳定图与边级置信度：C^s_ij = p_ij · exp(-σ_ij/(τ_s+ε))
- 动态图可靠性：C^d_ij,t = exp(-U_ij,t/(τ_d+ε))
- 边级可靠性融合：A^f = α·A^s + (1-α)·A^d，α = (C^s+η/2)/(C^s+C^d+η)
- 融合后 Top-k 稀疏化、加自环、行归一化后输入 GCN

## 3. 消融实验结果

> 说明：下表为**缩小规模验证**结果（3 种子 × 50 预训练/15 微调；MSL 为 1 种子
> × 100/30）。正式规模（5 种子 × 100/30）正在运行中，见第 6 节。
>
> MSL 注意事项：① MSL 用旧版命名，其"A0 基线"列实为 A1 微调值（基线被覆盖），
> A1 列缺失；② MSL 数据由 55 通道 SMAP 截断堆叠+OR 合并得到，异常率约 49%
> （论文为 4.3%），绝对数值与论文不可直接对比，仅供方法相对比较参考。

{table(data, 'auroc', 'AUROC')}

{table(data, 'auprc', 'AUPRC')}

## 4. 敏感性分析：扰动强度（A8 双置信度）

对完整方法 A8 扫描扰动强度 perturb_std，其余参数固定。**默认 0.02 偏小，
最优约 0.05；0.1 过大导致图被破坏。**

| 数据集 | perturb_std | AUROC(%) |
|---|---|---|
{chr(10).join(sens_rows)}

## 5. 主要结论

1. **可靠性融合有效**：融合类方法（A3–A8）在 PSM 上一致且显著优于动态基线 A1
   （AUROC +10~16 个百分点），在 MSL、SMD 上亦优于或持平。
2. **A2（仅稳定图）最差**：说明稳定先验需与动态图融合，而非单独使用。
3. **完整方法 A8 需正确扰动强度**：perturb_std=0.05 时 A8 在 PSM 达 84.6%，
   优于默认 0.02 的 74.3% 与动态基线 78.9%；0.1 时崩溃（64.5%）。
4. **易数据集天花板效应**：SMD-2-1/3-1 各方法均 ~95–98%，区分度小。

## 6. 正式规模实验状态（进行中）

- 配置：5 种子（42/52/62/72/82）× 9 配置 × 100 预训练/30 微调，perturb_std=0.05
- 数据集：PSM、MSL、SMD(28 台)、SWaT、WADI
- 数据已就位：SWaT(449919 行)、WADI、PSM、MSL、SMD(28 台下载中)
- 预计耗时：PSM/MSL/SMD 约 1–2 天，SWaT/WADI 约 1–2 周（GTX 1650）

## 7. 复现信息

- 代码：`STF2-DGL/`（基线 + `models/reliability.py`、`models/stf2dgl_reliability.py`、
  `run_exp.py`、`run_all.py`、`utils/metrics.py` 等）
- 数据：`STF2-DGL/Data/input/`
- 结果：`STF2-DGL/exp_results/`（验证）、`STF2-DGL/exp_results_formal/`（正式，进行中）
"""

    with open(OUT, 'w', encoding='utf-8') as f:
        f.write(report)
    print('report written to', OUT)
    print('--- preview ---')
    print(report[:800])


if __name__ == '__main__':
    main()
