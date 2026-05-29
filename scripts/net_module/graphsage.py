"""
GraphSAGE 嵌入 — 在共表达图上传播功能特征, 学习"功能×结构"联合表示

输入:
  - 邻接矩阵 (共表达网络, Spearman |r|>0.6 FDR<0.05)
  - 节点特征矩阵 (功能特征, 来自 functional_features.py)

输出:
  - 每个基因/物种的 d 维嵌入向量 (默认 32 维)
  - 图级嵌入 (可选, 用于样本/条件间的比较)

训练方式: 无监督 — 邻接矩阵重建 (link prediction proxy task)
  Loss = BCE(reconstructed_adj, true_adj) + L2_reg
"""

import numpy as np
import warnings
warnings.filterwarnings("ignore")


def _make_model(in_dim: int, hidden_dim: int, out_dim: int, n_layers: int = 2):
    """构建多层 GraphSAGE (纯 PyTorch, 无 PyG 依赖)"""
    import torch
    import torch.nn as nn

    class SAGELayer(nn.Module):
        """单层 GraphSAGE: mean 聚合邻居 + 自身拼接 → MLP"""
        def __init__(self, in_dim, out_dim):
            super().__init__()
            self.fc_self = nn.Linear(in_dim, out_dim)
            self.fc_neigh = nn.Linear(in_dim, out_dim)
            self.activation = nn.ReLU()

        def forward(self, x, adj_norm):
            # x: (n, in_dim), adj_norm: (n, n) row-normalized
            neighbor_msg = adj_norm @ x   # mean 聚合
            h_self = self.fc_self(x)
            h_neigh = self.fc_neigh(neighbor_msg)
            return self.activation(h_self + h_neigh)

    class MultiLayerSAGE(nn.Module):
        def __init__(self, in_dim, hidden_dim, out_dim, n_layers):
            super().__init__()
            layers = []
            for i in range(n_layers):
                din = in_dim if i == 0 else hidden_dim
                dout = hidden_dim if i < n_layers - 1 else out_dim
                layers.append(SAGELayer(din, dout))
            self.layers = nn.ModuleList(layers)
            self.dropout = nn.Dropout(0.2)

        def forward(self, x, adj_norm):
            for i, layer in enumerate(self.layers):
                x = layer(x, adj_norm)
                if i < len(self.layers) - 1:
                    x = self.dropout(x)
            return x  # (n, out_dim)

    return MultiLayerSAGE(in_dim, hidden_dim, out_dim, n_layers)


def _row_normalize(adj: np.ndarray) -> np.ndarray:
    """行归一化: D^{-1} A (mean 聚合的归一化)"""
    degrees = adj.sum(axis=1)
    degrees = np.where(degrees > 0, degrees, 1.0)
    return adj / degrees[:, np.newaxis]


def train_graphsage(
    adj_matrix: np.ndarray,
    node_features: np.ndarray,
    embedding_dim: int = 32,
    hidden_dim: int = 128,
    n_layers: int = 2,
    epochs: int = 300,
    lr: float = 0.005,
    patience: int = 30,
    verbose: bool = True,
) -> np.ndarray:
    """
    在给定图上训练 GraphSAGE，返回节点嵌入矩阵。

    参数:
        adj_matrix:     (n, n) 邻接矩阵 (非零值表示边, 正/负权重)
        node_features:  (n, d_in) 节点特征矩阵 (功能特征)
        embedding_dim:  输出嵌入维度
        hidden_dim:     隐藏层维度
        n_layers:       GraphSAGE 层数 (2 表示 2-hop 邻居)
        epochs:         最大训练轮数
        lr:             学习率
        patience:       早停耐心值
        verbose:        是否打印训练进度

    返回:
        embeddings: (n, embedding_dim) 节点嵌入矩阵
    """
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n = adj_matrix.shape[0]

    # 无图的退化情况
    if n <= 1 or (adj_matrix != 0).sum() <= 2:
        if verbose:
            print("[GraphSAGE] 图太小或无边, 返回 PCA 初始化嵌入")
        # 对节点特征做简单降维
        u, s, _ = np.linalg.svd(node_features, full_matrices=False)
        k = min(embedding_dim, s.shape[0])
        emb = (u[:, :k] * s[:k]) if k > 0 else np.zeros((n, embedding_dim))
        if emb.shape[1] < embedding_dim:
            emb = np.pad(emb, ((0, 0), (0, embedding_dim - emb.shape[1])))
        return emb.astype(np.float32)

    # 准备数据
    adj_binary = (adj_matrix != 0).astype(np.float32)
    adj_norm = _row_normalize(np.abs(adj_matrix).astype(np.float32))

    x = torch.tensor(node_features, dtype=torch.float).to(device)
    adj_t = torch.tensor(adj_binary, dtype=torch.float).to(device)
    adj_norm_t = torch.tensor(adj_norm, dtype=torch.float).to(device)

    model = _make_model(
        in_dim=node_features.shape[1],
        hidden_dim=hidden_dim,
        out_dim=embedding_dim,
        n_layers=n_layers,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=10
    )

    best_loss = float("inf")
    best_emb = None
    no_improve = 0

    # 收集正负边索引
    pos_edges = np.argwhere(adj_binary > 0)
    neg_candidates = np.argwhere(adj_binary == 0)
    n_pos = len(pos_edges)
    neg_sample_size = min(n_pos * 3, len(neg_candidates))  # 负样本=正样本×3

    if n_pos == 0:
        if verbose:
            print("[GraphSAGE] 无边, 返回 PCA 初始化嵌入")
        u, s, _ = np.linalg.svd(node_features, full_matrices=False)
        k = min(embedding_dim, s.shape[0])
        emb = (u[:, :k] * s[:k]) if k > 0 else np.zeros((n, embedding_dim))
        if emb.shape[1] < embedding_dim:
            emb = np.pad(emb, ((0, 0), (0, embedding_dim - emb.shape[1])))
        return emb.astype(np.float32)

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()

        h = model(x, adj_norm_t)

        # 负采样: 随机选取 neg_sample_size 个负边
        neg_idx = np.random.choice(len(neg_candidates), size=neg_sample_size, replace=False)
        neg_edges = neg_candidates[neg_idx]

        # 正边分数
        pos_scores = torch.sigmoid((h[pos_edges[:, 0]] * h[pos_edges[:, 1]]).sum(dim=1))
        pos_targets = torch.ones(len(pos_edges), device=device)
        pos_loss = torch.nn.functional.binary_cross_entropy(pos_scores, pos_targets)

        # 负边分数
        neg_scores = torch.sigmoid((h[neg_edges[:, 0]] * h[neg_edges[:, 1]]).sum(dim=1))
        neg_targets = torch.zeros(len(neg_edges), device=device)
        neg_loss = torch.nn.functional.binary_cross_entropy(neg_scores, neg_targets)

        loss = pos_loss + neg_loss

        # L2 正则
        l2 = sum(p.pow(2.0).sum() for p in model.parameters())
        total_loss = loss + 0.0001 * l2

        total_loss.backward()
        optimizer.step()
        scheduler.step(total_loss.item())

        if total_loss.item() < best_loss - 1e-4:
            best_loss = total_loss.item()
            model.eval()
            with torch.no_grad():
                best_emb = model(x, adj_norm_t).cpu().numpy()
            no_improve = 0
        else:
            no_improve += 1

        if verbose and (epoch + 1) % 100 == 0:
            print(f"  [GraphSAGE] epoch {epoch+1}/{epochs} | pos_loss={pos_loss.item():.4f} "
                  f"neg_loss={neg_loss.item():.4f} | total={total_loss.item():.4f}")

        if no_improve >= patience:
            if verbose:
                print(f"  [GraphSAGE] 早停 @ epoch {epoch+1}, best_loss={best_loss:.4f}")
            break

    if best_emb is None:
        model.eval()
        with torch.no_grad():
            best_emb = model(x, adj_norm_t).cpu().numpy()

    # 归一化嵌入 (单位球面)
    norms = np.linalg.norm(best_emb, axis=1, keepdims=True)
    norms = np.where(norms > 0, norms, 1.0)
    embeddings = best_emb / norms

    if verbose:
        print(f"[GraphSAGE] 嵌入: {n}节点 × {embedding_dim}维, "
              f"最终 loss={best_loss:.4f}, 设备={device}")

    return embeddings.astype(np.float32)
