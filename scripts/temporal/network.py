"""
相关网络构建模块 - 滑动窗口 Spearman 相关 + 稀疏化

核心思路:
  - 不是每个时间点单独建网（样本太少）
  - 也不是全时间点建一张大网（丢失时间动态）
  - 而是用滑动窗口: 取连续k个时间点的所有重复样本, 计算一张网络
  - 窗口滑动 → 得到 N-k+1 张网络 → 每张网络代表该时间窗口的群落关系结构

每张网络的构建:
  1. Spearman 相关 (基于TPM表达量)
  2. 阈值化: |r| > 0.6 且 FDR校正 p < 0.05
  3. 边权重设为 r (保留正负号), 用于后续特征提取
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from scipy.sparse import csr_matrix
from statsmodels.stats.multitest import multipletests
from pathlib import Path
from typing import Optional


def _spearman_r_p(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    高效计算物种×物种的Spearman相关矩阵和p值矩阵。

    参数:
        matrix: (n_samples, n_species) 表达矩阵

    返回:
        corr: (n_species, n_species) 相关矩阵
        pval: (n_species, n_species) p值矩阵
    """
    n_species = matrix.shape[1]
    corr = np.zeros((n_species, n_species))
    pval = np.ones((n_species, n_species))

    # 只计算上三角 (对称)
    for i in range(n_species):
        for j in range(i + 1, n_species):
            x = matrix[:, i]
            y = matrix[:, j]
            # 跳过恒定值列
            if np.std(x) == 0 or np.std(y) == 0:
                continue
            r, p = spearmanr(x, y)
            corr[i, j] = corr[j, i] = r
            pval[i, j] = pval[j, i] = p

    # 对角线为自相关
    np.fill_diagonal(corr, 1.0)
    np.fill_diagonal(pval, 0.0)

    return corr, pval


def _fdr_threshold(
    corr: np.ndarray,
    pval: np.ndarray,
    r_threshold: float = 0.6,
    p_threshold: float = 0.05,
) -> np.ndarray:
    """
    使用FDR校正 + 相关系数阈值筛选显著的边。

    返回:
        adj: 邻接矩阵 (n_species, n_species), 显著边保留r值, 否则为0
    """
    n = pval.shape[0]
    # 提取上三角p值 (不含对角线)
    upper_p = []
    upper_idx = []
    for i in range(n):
        for j in range(i + 1, n):
            upper_p.append(pval[i, j])
            upper_idx.append((i, j))

    if len(upper_p) == 0:
        return np.zeros((n, n))

    # Benjamini-Hochberg FDR校正
    reject, p_corrected, _, _ = multipletests(upper_p, alpha=p_threshold, method="fdr_bh")

    adj = np.zeros((n, n))
    for k, (i, j) in enumerate(upper_idx):
        r = corr[i, j]
        if reject[k] and abs(r) >= r_threshold:
            adj[i, j] = r
            adj[j, i] = r

    return adj


def build_sliding_window_networks(
    timepoint_agg: pd.DataFrame,
    normalized_table: pd.DataFrame,
    metadata: pd.DataFrame,
    window_size: int = 3,
    r_threshold: float = 0.6,
    p_threshold: float = 0.05,
) -> list[dict]:
    """
    滑动窗口构建一系列相关网络。

    对于每个窗口 [t, t+1, ..., t+window_size-1]:
      - 取该窗口内所有时间点的全部生物学重复样本
      - 用这些样本计算 Spearman 相关
      - FDR校正 + |r|阈值构建二值网络
      - 每张网络以其窗口中心时间点命名

    参数:
        timepoint_agg: (n_timepoints, n_species) 时间点聚合表 (用于确定窗口范围)
        normalized_table: (n_samples, n_species) 标准化表 (用于提取原始样本)
        metadata: 包含 SampleID, Timepoint 列
        window_size: 窗口大小 (时间点数)
        r_threshold: 相关系数阈值
        p_threshold: FDR校正后的显著性水平

    返回:
        networks: list[dict], 每个元素包含:
          - window_center: 窗口中心时间点标签
          - window_tps: 窗口内的时间点列表
          - adj_matrix: (n_species, n_species) 邻接矩阵
          - corr_matrix: (n_species, n_species) 完整相关矩阵
          - n_samples: 用于计算的样本数
    """
    tp_list = list(timepoint_agg.index)
    n_tp = len(tp_list)
    n_species = timepoint_agg.shape[1]

    if window_size > n_tp:
        print(f"[警告] 窗口大小({window_size})>时间点数({n_tp}), 使用全时间点")
        window_size = n_tp

    # 建立 SampleID -> Timepoint 映射
    id_to_tp = dict(zip(metadata["SampleID"], metadata["Timepoint"]))

    networks = []

    for start in range(0, n_tp - window_size + 1):
        window_tps = tp_list[start:start + window_size]
        center_idx = start + window_size // 2
        window_center = tp_list[center_idx]

        # 提取该窗口内所有生物学重复样本
        window_sample_ids = [
            sid for sid in normalized_table.index
            if id_to_tp.get(sid) in set(window_tps)
        ]
        if len(window_sample_ids) < 5:
            print(f"[窗口] {window_tps} 样本太少({len(window_sample_ids)}个), 跳过")
            continue

        window_data = normalized_table.loc[window_sample_ids].values

        # 计算 Spearman 相关
        corr, pval = _spearman_r_p(window_data)

        # FDR + 阈值筛选
        adj = _fdr_threshold(corr, pval, r_threshold=r_threshold,
                             p_threshold=p_threshold)

        n_edges = int((adj != 0).sum() / 2)
        n_pos = int((adj > 0).sum() / 2)
        n_neg = int((adj < 0).sum() / 2)

        networks.append({
            "window_center": window_center,
            "window_tps": list(window_tps),
            "adj_matrix": adj,
            "corr_matrix": corr,
            "n_samples": len(window_sample_ids),
            "n_edges": n_edges,
            "n_pos_edges": n_pos,
            "n_neg_edges": n_neg,
            "species_list": list(timepoint_agg.columns),
        })

        print(f"[窗口] {list(window_tps)} → 中心={window_center}, "
              f"样本={len(window_sample_ids)}, 边={n_edges} (正{n_pos}, 负{n_neg})")

    print(f"\n[建网完成] {n_tp}时间点 × 窗口大小{window_size} → {len(networks)}张网络")
    return networks


def build_global_network(
    normalized_table: pd.DataFrame,
    r_threshold: float = 0.6,
    p_threshold: float = 0.05,
) -> dict:
    """
    构建全局网络 (所有时间点一起用, 不区分窗口)。

    当时间点太少(<8)时使用此函数代替滑动窗口。
    """
    data = normalized_table.values
    corr, pval = _spearman_r_p(data)
    adj = _fdr_threshold(corr, pval, r_threshold=r_threshold,
                         p_threshold=p_threshold)

    n_edges = int((adj != 0).sum() / 2)
    n_pos = int((adj > 0).sum() / 2)
    n_neg = int((adj < 0).sum() / 2)

    print(f"[全局网络] {normalized_table.shape[0]}样本 → "
          f"{normalized_table.shape[1]}节点, {n_edges}边 (正{n_pos}, 负{n_neg})")

    return {
        "window_center": "global",
        "window_tps": ["global"],
        "adj_matrix": adj,
        "corr_matrix": corr,
        "n_samples": normalized_table.shape[0],
        "n_edges": n_edges,
        "n_pos_edges": n_pos,
        "n_neg_edges": n_neg,
        "species_list": list(normalized_table.columns),
    }
