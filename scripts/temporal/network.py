"""
相关网络构建模块 - Spearman 相关 + 软加权 (WGCNA 风格)

核心思路:
  - 计算 Spearman 相关矩阵
  - 软加权: adj = |r|^β, β 通过 scale-free topology 自动选择
  - 保留正/负相关信息: adj_pos = r^β (r>0), adj_neg = |r|^β (r<0)
  - 滑动窗口: 取连续k个时间点的所有重复样本, 计算一张网络

每张网络的构建:
  1. Spearman 相关 (基于TPM表达量)
  2. 软加权: |r|^β, β 自动选择 (scale-free topology R² > 0.8, fallback β=6)
  3. 正负图分开保存, 供 GraphSAGE 双图训练
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, linregress
from pathlib import Path
from typing import Optional, Tuple


def _spearman_r_p(matrix: np.ndarray) -> tuple:
    """
    计算物种×物种的Spearman相关矩阵和p值矩阵。

    参数:
        matrix: (n_samples, n_species) 表达矩阵

    返回:
        corr: (n_species, n_species) 相关矩阵
        pval: (n_species, n_species) p值矩阵
    """
    n_species = matrix.shape[1]
    corr = np.zeros((n_species, n_species))
    pval = np.ones((n_species, n_species))

    for i in range(n_species):
        for j in range(i + 1, n_species):
            x = matrix[:, i]
            y = matrix[:, j]
            if np.std(x) == 0 or np.std(y) == 0:
                continue
            r, p = spearmanr(x, y)
            corr[i, j] = corr[j, i] = r
            pval[i, j] = pval[j, i] = p

    np.fill_diagonal(corr, 1.0)
    np.fill_diagonal(pval, 0.0)

    return corr, pval


def _select_beta(corr: np.ndarray, max_beta: int = 20, target_r2: float = 0.8) -> Tuple[int, float, float]:
    """
    遍历 β=1..max_beta, 选择第一个使 scale-free topology R² >= target_r2 的 β。
    若都不满足, 返回默认 β=6。

    参数:
        corr: (n, n) 相关矩阵
        max_beta: 最大尝试的 β 值
        target_r2: 目标 R² 阈值

    返回:
        beta: 选定的 β 值
        best_r2: 该 β 对应的 R²
        slope: 该 β 对应的无标度斜率
    """
    abs_corr = np.abs(corr)
    np.fill_diagonal(abs_corr, 0)

    best_beta, best_r2, best_slope = 6, 0.0, 0.0
    fallback_r2, fallback_slope = 0.0, 0.0

    for beta in range(1, max_beta + 1):
        adj_soft = abs_corr ** beta
        degrees = adj_soft.sum(axis=1)
        degrees = degrees[degrees > 0]

        if len(degrees) < 10:
            continue

        log_k = np.log10(degrees)
        n_bins = min(30, len(np.unique(log_k)))
        hist, bin_edges = np.histogram(log_k, bins=n_bins, density=True)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        valid = hist > 0

        if valid.sum() < 3:
            continue

        slope, _, r_value, _, _ = linregress(bin_centers[valid], np.log10(hist[valid]))
        r_squared = r_value ** 2

        if beta == 6:
            fallback_r2, fallback_slope = r_squared, slope

        if best_beta == 6 and r_squared >= target_r2:
            best_beta, best_r2, best_slope = beta, r_squared, slope
            break

        if r_squared > best_r2:
            best_r2, best_slope = r_squared, slope

    if best_beta == 6 and best_r2 < target_r2:
        best_r2 = fallback_r2
        best_slope = fallback_slope

    print(f"[软阈值] β={best_beta}, scale-free R²={best_r2:.4f}, slope={best_slope:.4f}")
    return best_beta, best_r2, best_slope


def _soft_weight(corr: np.ndarray, beta: int, sparsify_pct: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """
    软加权: adj_pos = r^β (r>0), adj_neg = |r|^β (r<0)

    参数:
        corr: (n, n) Spearman 相关矩阵
        beta: 软阈值幂次
        sparsify_pct: 稀疏化比例 (0=全连接, 0.5=保留top 0.5%最强|r|边/节点)
                      用于 GraphSAGE 训练, 防止全连接图导致嵌入坍缩

    返回:
        adj: 带符号的软加权邻接矩阵 (正/负)
        adj_pos: 仅正相关的软加权矩阵
        adj_neg: 仅负相关的软加权矩阵
    """
    n = corr.shape[0]
    adj_pos = np.where(corr > 0, corr ** beta, 0.0)
    adj_neg = np.where(corr < 0, (-corr) ** beta, 0.0)
    adj = adj_pos - adj_neg
    np.fill_diagonal(adj_pos, 0)
    np.fill_diagonal(adj_neg, 0)
    np.fill_diagonal(adj, 0)

    # 稀疏化: 每节点保留 top sparsify_pct% 最强 |r| 边, 用于 GraphSAGE 训练
    if sparsify_pct > 0:
        k_per_node = max(3, int(n * sparsify_pct / 100))
        corr_abs = np.abs(corr)
        np.fill_diagonal(corr_abs, 0)

        sparse_pos = np.zeros_like(adj_pos)
        sparse_neg = np.zeros_like(adj_neg)
        for i in range(n):
            # 正边 top-k
            pos_row = adj_pos[i].copy()
            if (pos_row > 0).sum() > k_per_node:
                top_k = np.argpartition(pos_row, -k_per_node)[-k_per_node:]
                mask = np.zeros(n, dtype=bool); mask[top_k] = True
                sparse_pos[i] = np.where(mask, pos_row, 0)
            else:
                sparse_pos[i] = pos_row
            # 负边 top-k
            neg_row = adj_neg[i].copy()
            if (neg_row > 0).sum() > k_per_node:
                top_k = np.argpartition(neg_row, -k_per_node)[-k_per_node:]
                mask = np.zeros(n, dtype=bool); mask[top_k] = True
                sparse_neg[i] = np.where(mask, neg_row, 0)
            else:
                sparse_neg[i] = neg_row

        # 对称化
        sparse_pos = (sparse_pos + sparse_pos.T) / 2
        sparse_neg = (sparse_neg + sparse_neg.T) / 2
        adj_pos, adj_neg = sparse_pos, sparse_neg
        adj = adj_pos - adj_neg

    return adj, adj_pos, adj_neg


def build_sliding_window_networks(
    timepoint_agg: pd.DataFrame,
    normalized_table: pd.DataFrame,
    metadata: pd.DataFrame,
    window_size: int = 3,
    r_threshold: Optional[float] = None,
    p_threshold: Optional[float] = None,
) -> list[dict]:
    """
    滑动窗口构建一系列相关网络。

    对于每个窗口 [t, t+1, ..., t+window_size-1]:
      - 取该窗口内所有时间点的全部生物学重复样本
      - 用这些样本计算 Spearman 相关
      - 软加权 (自动选 β)
      - 每张网络以其窗口中心时间点命名

    参数:
        timepoint_agg: (n_timepoints, n_species) 时间点聚合表 (用于确定窗口范围)
        normalized_table: (n_samples, n_species) 标准化表 (用于提取原始样本)
        metadata: 包含 SampleID, Timepoint 列
        window_size: 窗口大小 (时间点数)
        r_threshold: 保留参数 (软加权模式下不使用)
        p_threshold: 保留参数 (软加权模式下不使用)

    返回:
        networks: list[dict]
    """
    tp_list = list(timepoint_agg.index)
    n_tp = len(tp_list)
    n_species = timepoint_agg.shape[1]

    if window_size > n_tp:
        print(f"[警告] 窗口大小({window_size})>时间点数({n_tp}), 使用全时间点")
        window_size = n_tp

    id_to_tp = dict(zip(metadata["SampleID"], metadata["Timepoint"]))
    networks = []

    for start in range(0, n_tp - window_size + 1):
        window_tps = tp_list[start:start + window_size]
        center_idx = start + window_size // 2
        window_center = tp_list[center_idx]

        window_sample_ids = [
            sid for sid in normalized_table.index
            if id_to_tp.get(sid) in set(window_tps)
        ]
        if len(window_sample_ids) < 5:
            print(f"[窗口] {window_tps} 样本太少({len(window_sample_ids)}个), 跳过")
            continue

        window_data = normalized_table.loc[window_sample_ids].values

        corr, pval = _spearman_r_p(window_data)
        beta, r2, slope = _select_beta(corr)
        adj, adj_pos, adj_neg = _soft_weight(corr, beta)

        networks.append({
            "window_center": window_center,
            "window_tps": list(window_tps),
            "adj_matrix": adj,
            "adj_pos": adj_pos,
            "adj_neg": adj_neg,
            "corr_matrix": corr,
            "beta": beta,
            "scale_free_r2": r2,
            "scale_free_slope": slope,
            "n_samples": len(window_sample_ids),
            "n_edges": int((adj != 0).sum() / 2),
            "n_pos_edges": int((adj_pos > 0).sum() / 2),
            "n_neg_edges": int((adj_neg > 0).sum() / 2),
            "species_list": list(timepoint_agg.columns),
        })

        print(f"[窗口] {list(window_tps)} → 中心={window_center}, "
              f"样本={len(window_sample_ids)}, β={beta}, 正边={networks[-1]['n_pos_edges']}, "
              f"负边={networks[-1]['n_neg_edges']}")

    print(f"\n[建网完成] {n_tp}时间点 × 窗口大小{window_size} → {len(networks)}张网络")
    return networks


def build_global_network(
    normalized_table: pd.DataFrame,
    r_threshold: Optional[float] = None,
    p_threshold: Optional[float] = None,
) -> dict:
    """
    构建全局网络 (所有样本一起用, 不区分窗口)。软加权模式。

    参数:
        normalized_table: (n_samples, n_species) 标准化表达表
        r_threshold: 保留参数 (软加权模式下不使用)
        p_threshold: 保留参数 (软加权模式下不使用)
    """
    data = normalized_table.values
    corr, pval = _spearman_r_p(data)
    beta, r2, slope = _select_beta(corr)
    adj, adj_pos, adj_neg = _soft_weight(corr, beta, sparsify_pct=0.5)

    print(f"[全局网络] {normalized_table.shape[0]}样本 → "
          f"{normalized_table.shape[1]}节点, β={beta}, "
          f"稀疏化后边={(adj != 0).sum()/2:.0f}")

    return {
        "window_center": "global",
        "window_tps": ["global"],
        "adj_matrix": adj,
        "adj_pos": adj_pos,
        "adj_neg": adj_neg,
        "corr_matrix": corr,
        "beta": beta,
        "scale_free_r2": r2,
        "scale_free_slope": slope,
        "n_samples": normalized_table.shape[0],
        "n_edges": int((adj != 0).sum() / 2),
        "n_pos_edges": int((adj_pos > 0).sum() / 2),
        "n_neg_edges": int((adj_neg > 0).sum() / 2),
        "species_list": list(normalized_table.columns),
    }
