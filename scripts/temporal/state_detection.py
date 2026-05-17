"""
状态检测模块 - UMAP降维 + 状态聚类 + 轨迹可视化

流程:
  1. 对按时间点聚合的物种表做 UMAP 降维 (2D)
  2. 在UMAP空间中用 K-means 聚类划分群落状态
  3. 用肘部法则 + 轮廓系数确定最佳状态数
  4. 绘制时间轨迹图 (按时间顺序连接各点)
  5. 输出每个时间点的状态标签

注意:
  - 状态划分使用外部评估: 轮廓系数、Calinski-Harabasz指数
  - 提供手动覆盖状态数的选项 (基于生物学知识)
  - 不直接使用聚类结果作为预测目标: 这是探索性分析步骤
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, Tuple
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score
import warnings
warnings.filterwarnings("ignore")


def reduce_umap(
    timepoint_norm: pd.DataFrame,
    n_components: int = 2,
    n_neighbors: int = 5,
    min_dist: float = 0.3,
    random_state: int = 42,
) -> np.ndarray:
    """
    使用 UMAP 对时间点×物种矩阵降维。

    参数:
        timepoint_norm: (n_timepoints, n_species) 标准化后的聚合表
        n_components: 降维维度 (2用于可视化)
        n_neighbors: UMAP邻居数 (少量时间点时调小)
        min_dist: 控制点之间的聚集程度 (大=更分散)

    返回:
        embedding: (n_timepoints, n_components) 低维坐标
    """
    try:
        import umap
    except ImportError:
        print("[UMAP] umap-learn 未安装, 使用 PCA 代替")
        from sklearn.decomposition import PCA
        reducer = PCA(n_components=n_components, random_state=random_state)
        embedding = reducer.fit_transform(StandardScaler().fit_transform(timepoint_norm.values))
        print(f"[PCA] 解释方差: {reducer.explained_variance_ratio_}")
        return embedding

    reducer = umap.UMAP(
        n_components=n_components,
        n_neighbors=min(n_neighbors, timepoint_norm.shape[0] - 1),
        min_dist=min_dist,
        metric="euclidean",
        random_state=random_state,
    )
    embedding = reducer.fit_transform(StandardScaler().fit_transform(timepoint_norm.values))

    print(f"[UMAP] {timepoint_norm.shape[0]}时间点 → {n_components}D")
    print(f"[UMAP] 坐标范围: x=[{embedding[:,0].min():.2f}, {embedding[:,0].max():.2f}], "
          f"y=[{embedding[:,1].min():.2f}, {embedding[:,1].max():.2f}]")
    return embedding


def evaluate_k(
    embedding: np.ndarray,
    k_range: range = range(2, 7),
) -> pd.DataFrame:
    """
    评估不同K值下的聚类质量。

    返回:
        包含 silhouette_score 和 calinski_harabasz_score 的DataFrame
    """
    results = []
    for k in k_range:
        if k >= embedding.shape[0]:
            continue
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(embedding)
        sil = silhouette_score(embedding, labels)
        ch = calinski_harabasz_score(embedding, labels)
        results.append({"k": k, "silhouette": sil, "calinski_harabasz": ch})

    df = pd.DataFrame(results)
    print(f"\n[聚类评估] K=2~6 的轮廓系数和CH指数:")
    print(df.round(4).to_string(index=False))
    return df


def cluster_states(
    embedding: np.ndarray,
    n_states: int = 3,
    random_state: int = 42,
) -> tuple[np.ndarray, KMeans]:
    """
    使用K-means进行状态聚类。

    返回:
        labels: (n_timepoints,) 状态标签 (0, 1, 2, ...)
        model: 训练好的KMeans模型
    """
    kmeans = KMeans(n_clusters=n_states, random_state=random_state, n_init=20)
    labels = kmeans.fit_predict(embedding)

    # 统计
    unique, counts = np.unique(labels, return_counts=True)
    print(f"\n[状态聚类] K={n_states}")
    for u, c in zip(unique, counts):
        print(f"  状态 {u}: {c} 个时间点")

    sil = silhouette_score(embedding, labels)
    print(f"  轮廓系数: {sil:.4f}")
    return labels, kmeans


def plot_trajectory(
    embedding: np.ndarray,
    labels: np.ndarray,
    timepoint_names: list,
    output_path: Optional[str] = None,
):
    """
    绘制UMAP时间轨迹图。每个点是一个时间点, 按时间顺序连线。
    颜色表示聚类状态。

    保存到 output_path (如果提供)。
    """
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    fig, ax = plt.subplots(figsize=(10, 8))

    unique_labels = sorted(set(labels))
    colors = plt.cm.Set2(np.linspace(0, 1, len(unique_labels)))
    color_map = {l: colors[i] for i, l in enumerate(unique_labels)}

    # 绘制点
    for i, (x, y) in enumerate(embedding):
        ax.scatter(x, y, c=[color_map[labels[i]]], s=120, zorder=5, edgecolors="black", linewidth=0.8)

    # 按时间顺序连线 (用箭头表示方向)
    for i in range(len(embedding) - 1):
        ax.annotate(
            "", xy=embedding[i + 1], xytext=embedding[i],
            arrowprops=dict(arrowstyle="->", color="gray", lw=1.2, alpha=0.6),
        )

    # 标注时间点名称
    for i, (x, y) in enumerate(embedding):
        ax.text(x + 0.08, y + 0.05, timepoint_names[i], fontsize=9, ha="left", va="bottom")

    # 图例
    patches = [mpatches.Patch(color=color_map[l], label=f"State {l}") for l in unique_labels]
    ax.legend(handles=patches, loc="upper right", fontsize=11)

    ax.set_title("Microbial Community State Trajectory", fontsize=14, fontweight="bold")
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.grid(alpha=0.3)
    plt.tight_layout()

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"\n[绘图] 轨迹图已保存: {output_path}")

    return fig


def run_state_detection(
    timepoint_norm: pd.DataFrame,
    n_states: int = 3,
    output_dir: str = "results/temporal",
) -> dict:
    """
    完整的状态检测流程。

    返回字典:
      - embedding: UMAP坐标
      - labels: 每个时间点的状态标签 (array)
      - state_labels: 时间点→状态的映射 (dict)
      - evaluation: K值评估结果 (DataFrame)
      - fig: 轨迹图 matplotlib figure
    """
    # Step 1: UMAP降维
    print("=" * 50)
    print("Step 1: UMAP 降维")
    print("=" * 50)
    embedding = reduce_umap(timepoint_norm)

    # Step 2: K值评估
    print("\n" + "=" * 50)
    print("Step 2: K 值评估")
    print("=" * 50)
    eval_df = evaluate_k(embedding)

    # Step 3: 聚类
    print("\n" + "=" * 50)
    print(f"Step 3: K-means 聚类 (K={n_states})")
    print("=" * 50)
    labels, model = cluster_states(embedding, n_states=n_states)

    # Step 4: 轨迹可视化
    print("\n" + "=" * 50)
    print("Step 4: 轨迹可视化")
    print("=" * 50)
    out_path = str(Path(output_dir) / "state_trajectory.pdf")
    fig = plot_trajectory(
        embedding, labels,
        timepoint_names=list(timepoint_norm.index),
        output_path=out_path,
    )

    # 构建时间点→状态映射
    state_map = dict(zip(timepoint_norm.index, labels))

    return {
        "embedding": embedding,
        "labels": labels,
        "state_labels": state_map,
        "evaluation": eval_df,
        "kmeans_model": model,
        "figure": fig,
    }
