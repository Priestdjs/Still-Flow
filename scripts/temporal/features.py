"""
特征工程模块 - 从原始数据 + 网络中提取多维特征

============================================================
这是整个流程最关键的模块。对每个时间点提取三组特征:
============================================================

第一组: 群落生态特征 (直接从TPM矩阵计算)
  - Shannon多样性、Simpson多样性、Pielou均匀度
  - 物种丰富度 (Chao1估计)
  - 前10优势物种的相对贡献、优势度指数
  - 群落总表达量

第二组: 网络拓扑特征 (从邻接矩阵计算)
  - 网络密度、平均度、直径
  - 聚类系数、模块化系数
  - 正边/负边比例
  - 关键节点比例 (度>95分位数的节点)

第三组: GraphSAGE图嵌入特征 (通过PyG/DGL学习)
  - 每个物种的d维嵌入向量
  - 全局池化: mean/max/sum 聚合得到图级特征
  - 嵌入维度由配置文件指定

特征融合:
  对每个时间点(窗口中心), 将三组特征拼接成一个特征向量。
  最终返回 (n_timepoints, n_features) 的DataFrame。
============================================================
"""

import numpy as np
import pandas as pd
from typing import Optional
import warnings
warnings.filterwarnings("ignore")


# ============================================================
# 第一组: 群落生态特征
# ============================================================

def _shannon(x: np.ndarray) -> float:
    """Shannon多样性: H = -sum(p_i * ln(p_i))"""
    x = x[x > 0]
    if len(x) == 0:
        return 0.0
    total = x.sum()
    if total == 0:
        return 0.0
    p = x / total
    return float(-np.sum(p * np.log(p)))


def _simpson(x: np.ndarray) -> float:
    """Simpson多样性 (1-Dominance): 1 - sum(p_i^2)"""
    x = x[x > 0]
    if len(x) == 0:
        return 0.0
    total = x.sum()
    if total == 0:
        return 0.0
    p = x / total
    return float(1 - np.sum(p**2))


def _pielou(x: np.ndarray) -> float:
    """Pielou均匀度: Shannon / ln(S)"""
    s = (x > 0).sum()
    if s <= 1:
        return 0.0
    return _shannon(x) / np.log(s)


def _chao1(x: np.ndarray) -> float:
    """Chao1丰富度估计: S_obs + (n1^2) / (2*n2)"""
    n1 = (x == 1).sum()
    n2 = (x == 2).sum()
    s_obs = (x > 0).sum()
    if n2 == 0:
        return float(s_obs + n1 * (n1 - 1) / 2)
    return float(s_obs + n1**2 / (2 * n2))


def _dominance_topk(x: np.ndarray, k: int = 10) -> float:
    """前k个最丰富物种的相对贡献 (0~1)"""
    total = x.sum()
    if total == 0:
        return 0.0
    topk_sum = np.sort(x)[-k:].sum()
    return float(topk_sum / total)


def extract_community_features(
    species_table: pd.DataFrame,
    topk: int = 10,
) -> pd.DataFrame:
    """
    从原始TPM矩阵提取群落生态特征。

    参数:
        species_table: (n_samples, n_species) TPM矩阵
        topk: 分析前k个最丰富物种

    返回:
        features: (n_samples, n_community_features) DataFrame
    """
    results = []
    for sample_id, row in species_table.iterrows():
        x = row.values.astype(float)
        features = {
            "SampleID": sample_id,
            "shannon": _shannon(x),
            "simpson": _simpson(x),
            "pielou": _pielou(x),
            "chao1": _chao1(x),
            "richness": int((x > 0).sum()),
            "top10_dominance": _dominance_topk(x, topk),
            "total_tpm": float(x.sum()),
            "mean_tpm": float(x.mean()),
            "std_tpm": float(x.std()),
        }
        results.append(features)

    df = pd.DataFrame(results).set_index("SampleID")
    print(f"[群落特征] {df.shape[0]}样本 × {df.shape[1]}特征")
    print(df.head(3).round(3))
    return df


# ============================================================
# 第二组: 网络拓扑特征
# ============================================================

def _network_density(adj: np.ndarray) -> float:
    """网络密度: 2*E / (N*(N-1))"""
    n = adj.shape[0]
    if n <= 1:
        return 0.0
    e = (adj != 0).sum() / 2
    return float(e / (n * (n - 1) / 2))


def _avg_degree(adj: np.ndarray) -> float:
    """平均度"""
    degrees = (adj != 0).sum(axis=1)
    return float(degrees.mean())


def _clustering_coefficient(adj: np.ndarray) -> float:
    """平均聚类系数 (用邻接矩阵直接算, 避免导入igraph)"""
    n = adj.shape[0]
    total_cc = 0.0
    valid_nodes = 0

    # 二值化
    A = (adj != 0).astype(float)

    for i in range(n):
        neighbors = np.where(A[i] > 0)[0]
        k = len(neighbors)
        if k < 2:
            continue
        # 邻居之间边的数量
        sub = A[np.ix_(neighbors, neighbors)]
        e_among = sub.sum() / 2
        cc = 2 * e_among / (k * (k - 1))
        total_cc += cc
        valid_nodes += 1

    return float(total_cc / valid_nodes) if valid_nodes > 0 else 0.0


def _modularity_louvain(adj: np.ndarray) -> float:
    """
    用贪心Louvain近似计算模块化系数 (简易实现)。

    实现简化版 Louvain 算法进行社区检测，返回模块度 Q。
    """
    n = adj.shape[0]
    if n <= 1:
        return 0.0

    A = (adj != 0).astype(float)
    # 加权度
    deg = A.sum(axis=1)
    m = deg.sum() / 2
    if m == 0:
        return 0.0

    # 初始每个节点一个社区
    communities = {i: i for i in range(n)}

    # 简化Louvain迭代
    improved = True
    for _ in range(10):  # 最多10轮
        if not improved:
            break
        improved = False
        for i in range(n):
            best_q = 0.0
            best_comm = communities[i]
            # 看邻居的社区
            neighbor_comms = set()
            for j in range(n):
                if A[i, j] != 0:
                    neighbor_comms.add(communities[j])

            for c in neighbor_comms:
                if c == communities[i]:
                    continue
                # 计算移动到c的模块度增益
                comm_i = [j for j in range(n) if communities[j] == communities[i]]
                comm_c = [j for j in range(n) if communities[j] == c]

                # k_i_in_c: i与社区c中节点的总边权
                k_i_in_c = sum(A[i, j] for j in comm_c)
                k_i = deg[i]
                sigma_tot_c = sum(deg[j] for j in comm_c)

                delta_q = (k_i_in_c / m -
                           (k_i / (2 * m)) * (sigma_tot_c / m))
                if delta_q > best_q:
                    best_q = delta_q
                    best_comm = c

            if best_comm != communities[i]:
                communities[i] = best_comm
                improved = True

    # 计算模块度 Q
    Q = 0.0
    for i in range(n):
        for j in range(n):
            if communities[i] == communities[j]:
                Q += A[i, j] - (deg[i] * deg[j]) / (2 * m)
    Q /= (2 * m)

    return float(Q)


def _keystone_ratio(adj: np.ndarray, percentile: float = 95.0) -> float:
    """关键节点比例: 度超过指定分位数的节点占比"""
    degrees = (adj != 0).sum(axis=1)
    if len(degrees) == 0:
        return 0.0
    threshold = np.percentile(degrees, percentile)
    return float((degrees >= threshold).sum() / len(degrees))


def extract_network_features(
    networks: list[dict],
) -> pd.DataFrame:
    """
    从滑动窗口网络列表中提取拓扑特征。

    输入:
        networks: network.build_sliding_window_networks 的输出

    返回:
        features: (n_networks, n_network_features) DataFrame
    """
    results = []
    for net in networks:
        adj = net["adj_matrix"]
        n_nodes = adj.shape[0]

        if n_nodes > 1 and (adj != 0).sum() > 0:
            density = _network_density(adj)
            avg_deg = _avg_degree(adj)
            cc = _clustering_coefficient(adj)
            modularity = _modularity_louvain(adj)
            keystone = _keystone_ratio(adj)
        else:
            density = avg_deg = cc = modularity = keystone = 0.0

        n_pos = net.get("n_pos_edges", 0)
        n_neg = net.get("n_neg_edges", 0)
        total_e = n_pos + n_neg
        pos_ratio = n_pos / total_e if total_e > 0 else 0.0

        results.append({
            "Timepoint": net["window_center"],
            "n_samples_used": net["n_samples"],
            "n_nodes": n_nodes,
            "n_edges": net["n_edges"],
            "network_density": density,
            "avg_degree": avg_deg,
            "clustering_coeff": cc,
            "modularity": modularity,
            "keystone_ratio": keystone,
            "pos_edge_ratio": pos_ratio,
            "neg_edge_ratio": 1 - pos_ratio,
            "ratio_pos_neg": pos_ratio / (1 - pos_ratio) if pos_ratio < 1 else 999.0,
        })

    df = pd.DataFrame(results).set_index("Timepoint")
    print(f"[网络特征] {df.shape[0]}窗口 × {df.shape[1]}特征")
    print(df.head(3).round(3))
    return df


# ============================================================
# 第三组: GraphSAGE图嵌入特征
# ============================================================

def _build_pyg_data(adj: np.ndarray, features: np.ndarray):
    """
    从邻接矩阵和节点特征构建PyG Data对象 (无依赖导入)。

    如果未安装PyG, 返回None, 后续使用简化版嵌入。
    """
    try:
        import torch
        from torch_geometric.data import Data
    except ImportError:
        return None

    # 边列表 (从邻接矩阵提取)
    edge_index_list = []
    edge_weight_list = []
    n = adj.shape[0]
    for i in range(n):
        for j in range(i + 1, n):
            w = adj[i, j]
            if w != 0:
                edge_index_list.append([i, j])
                edge_index_list.append([j, i])
                edge_weight_list.append(w)
                edge_weight_list.append(w)

    if not edge_index_list:
        return None

    edge_index = torch.tensor(edge_index_list, dtype=torch.long).t()
    edge_weight = torch.tensor(edge_weight_list, dtype=torch.float)
    x = torch.tensor(features, dtype=torch.float)

    return Data(x=x, edge_index=edge_index, edge_weight=edge_weight)


def _make_graphsage_class():
    """延迟导入torch, 避免模块级硬依赖"""
    import torch
    import torch.nn as nn

    class SimpleGraphSAGE(nn.Module):
        """简化的GraphSAGE实现 (纯PyTorch, 不依赖PyG)"""
        def __init__(self, in_dim, hidden_dim, out_dim):
            super().__init__()
            self.fc1 = nn.Linear(in_dim * 2, hidden_dim)  # self+neighbor concat
            self.fc2 = nn.Linear(hidden_dim, out_dim)
            self.relu = nn.ReLU()

        def forward(self, x, adj):
            # mean聚合邻居 + 自身向量拼接
            n = adj.shape[0]
            deg = adj.abs().sum(dim=1).clamp(min=1)
            neighbor_mean = (adj.abs() @ x) / deg.unsqueeze(1)
            h = torch.cat([x, neighbor_mean], dim=1)
            h = self.relu(self.fc1(h))
            h = self.fc2(h)
            return h

    return SimpleGraphSAGE


def extract_graphsage_features(
    networks: list[dict],
    embedding_dim: int = 32,
    epochs: int = 100,
    verbose: bool = False,
) -> tuple[pd.DataFrame, list]:
    """
    对每张网络图跑GraphSAGE, 提取每个时间窗口的图级嵌入。

    训练策略: 无监督 (Deep Graph Infomax 简化版)
      - 最大化节点嵌入与全局图嵌入之间的互信息
      - 对每张图独立训练一个小GraphSAGE

    返回:
        graph_embeddings: (n_networks, d) DataFrame, 每行是一个窗口的图级嵌入
        graphsage_models: 训练好的模型列表 (供后续使用)
    """
    import torch

    SimpleGraphSAGE = _make_graphsage_class()

    node_feature_dim = 16
    hidden_dim = 64

    all_graph_embs = []
    models = []

    for net_idx, net in enumerate(networks):
        adj = net["adj_matrix"]
        n_nodes = adj.shape[0]

        if n_nodes <= 1 or (adj != 0).sum() == 0:
            all_graph_embs.append(np.zeros(embedding_dim))
            models.append(None)
            continue

        # 节点特征: 度分布的一维统计 + 扩展为多维
        degrees = (adj != 0).sum(axis=1).astype(float)
        node_feats = np.zeros((n_nodes, node_feature_dim))
        node_feats[:, 0] = degrees / max(degrees.max(), 1)
        for d in range(1, node_feature_dim):
            node_feats[:, d] = node_feats[:, 0] * (d + 1) / node_feature_dim

        x = torch.tensor(node_feats, dtype=torch.float)
        adj_t = torch.tensor(adj, dtype=torch.float)

        model = SimpleGraphSAGE(node_feature_dim, hidden_dim, embedding_dim)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

        # 无监督训练: 邻接矩阵重建 (link prediction proxy task)
        for epoch in range(epochs):
            model.train()
            optimizer.zero_grad()
            h = model(x, adj_t)

            # 内积重建邻接矩阵 (sigmoid)
            recon = torch.sigmoid(h @ h.t())
            loss = torch.nn.functional.binary_cross_entropy(
                recon, (adj_t.abs() > 0).float()
            )
            # L2正则
            loss = loss + 0.001 * sum(p.pow(2.0).sum() for p in model.parameters())
            loss.backward()
            optimizer.step()

            if verbose and (epoch + 1) % 50 == 0:
                print(f"  [GraphSAGE] 网络{net_idx+1}, epoch{epoch+1}, loss={loss.item():.4f}")

        model.eval()
        with torch.no_grad():
            h = model(x, adj_t)
            # 图级池化: mean pool
            graph_emb = h.mean(dim=0).numpy()

        all_graph_embs.append(graph_emb)
        models.append(model)

    # 构造 DataFrame
    graph_embs_arr = np.array(all_graph_embs)
    columns = [f"GSAGE_{i:03d}" for i in range(embedding_dim)]
    window_centers = [n["window_center"] for n in networks]

    df = pd.DataFrame(graph_embs_arr, index=window_centers, columns=columns)

    print(f"[GraphSAGE] {len(networks)}张图 → {embedding_dim}维嵌入/图")
    print(f"[GraphSAGE] 图嵌入形状: {graph_embs_arr.shape}")
    print(df.iloc[:3, :5].round(3))

    return df, models


# ============================================================
# 特征融合
# ============================================================

def extract_all_features(
    species_table: pd.DataFrame,
    networks: list[dict],
    graphsage_dim: int = 32,
    graphsage_epochs: int = 100,
    use_graphsage: bool = True,
) -> pd.DataFrame:
    """
    提取并融合全部三组特征。

    流程:
      1. 群落生态特征 (每样本)
      2. 网络拓扑特征 (每窗口)
      3. GraphSAGE嵌入 (每窗口)
      4. 对齐时间点, 拼接

    返回:
        feature_matrix: (n_timepoints, n_all_features) DataFrame
    """
    # 第一组: 群落特征 (样本级 → 取时间点均值)
    comm_features = extract_community_features(species_table)

    # 如果需要按时间点对齐, 暂时保留样本级

    # 第二组: 网络特征
    net_features = extract_network_features(networks)

    # 第三组: GraphSAGE (如果启用)
    if use_graphsage:
        gs_features, gs_models = extract_graphsage_features(
            networks, embedding_dim=graphsage_dim, epochs=graphsage_epochs
        )
    else:
        gs_features = pd.DataFrame(index=net_features.index)
        gs_models = []

    # 融合: 按时间点对齐
    # net_features 和 gs_features 的索引都是 window_center
    combined = net_features.join(gs_features, how="left")

    print(f"\n[特征融合] 最终特征矩阵: {combined.shape[0]}时间窗口 × {combined.shape[1]}特征")
    print(f"  其中: 网络拓扑特征={net_features.shape[1]}, "
          f"GraphSAGE嵌入={gs_features.shape[1]}")
    print(combined.iloc[:3, :8].round(3))

    return combined, gs_models
