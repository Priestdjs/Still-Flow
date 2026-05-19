"""
可视化 — 功能模块分析的图表输出

产出:
  - embedding_umap.pdf:   嵌入空间 UMAP 图 (按模块着色)
  - module_network.pdf:   模块级网络 (模块间的功能关联)
  - enrichment_heatmap.pdf: 模块功能富集热图
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional
import warnings
warnings.filterwarnings("ignore")


def plot_umap_embedding(
    umap_coords: np.ndarray,
    module_assignments: pd.DataFrame,
    output_path: Optional[str] = None,
):
    """绘制嵌入空间 UMAP 散点图 (按模块着色)"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 合并模块标签
    labels = module_assignments["module"].values
    unique_mods = sorted(set(labels))

    fig, ax = plt.subplots(figsize=(10, 8))

    colors = plt.cm.tab20(np.linspace(0, 1, max(len(unique_mods), 1)))
    for i, mod in enumerate(unique_mods):
        mask = labels == mod
        ax.scatter(
            umap_coords[mask, 0], umap_coords[mask, 1],
            c=[colors[i]], label=f"Module {mod} ({mask.sum()})",
            s=8, alpha=0.7, edgecolors="none",
        )

    ax.legend(loc="upper right", fontsize=8, ncol=2, markerscale=3)
    ax.set_title("Functional Module Embedding Landscape (UMAP)", fontsize=14, fontweight="bold")
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.set_aspect("equal")
    plt.tight_layout()

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"[绘图] UMAP 嵌入图 → {output_path}")

    plt.close()
    return fig


def plot_module_network(
    module_assignments: pd.DataFrame,
    adj_matrix: np.ndarray,
    gene_names: list,
    output_path: Optional[str] = None,
):
    """
    绘制模块级网络: 节点=模块, 边=模块间基因共表达量总和。

    模块节点大小 ∝ 基因数, 边粗细 ∝ 跨模块边权重总和。
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import networkx as nx

    gene_to_idx = {g: i for i, g in enumerate(gene_names)}
    assign = module_assignments.set_index("gene")
    modules = sorted([m for m in assign["module"].unique() if m >= 0])

    if len(modules) <= 1:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        print("[绘图] 仅1个模块, 创建空白模块网络图")
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, "Only 1 module detected\n(insufficient functional signal)",
                ha="center", va="center", transform=ax.transAxes, fontsize=12)
        ax.set_title("Module Network (N/A)")
        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
        return fig

    n_mod = len(modules)
    mod_sizes = [0] * n_mod
    mod_edges = np.zeros((n_mod, n_mod))

    for i, gi in enumerate(gene_names):
        if gi not in gene_to_idx or gi not in assign.index:
            continue
        mi = assign.loc[gi, "module"]
        if mi < 0:
            continue
        mod_sizes[mi] += 1
        for j in range(i + 1, len(gene_names)):
            gj = gene_names[j]
            if gj not in assign.index:
                continue
            mj = assign.loc[gj, "module"]
            if mj < 0:
                continue
            w = abs(adj_matrix[i, j])
            if w > 0 and mi != mj:
                mod_edges[mi, mj] += w
                mod_edges[mj, mi] += w

    G = nx.Graph()
    for m in range(n_mod):
        G.add_node(f"M{m}", size=mod_sizes[m])

    for mi in range(n_mod):
        for mj in range(mi + 1, n_mod):
            if mod_edges[mi, mj] > 0:
                G.add_edge(f"M{mi}", f"M{mj}", weight=mod_edges[mi, mj])

    fig, ax = plt.subplots(figsize=(10, 8))
    pos = nx.spring_layout(G, seed=42, k=2)

    node_sizes = [G.nodes[n]["size"] * 30 for n in G.nodes()]
    edge_widths = [G.edges[e]["weight"] * 0.1 for e in G.edges()]

    nx.draw_networkx_nodes(G, pos, node_size=node_sizes, node_color="lightblue",
                          edgecolors="navy", linewidths=1.5, ax=ax)
    if G.edges():
        nx.draw_networkx_edges(G, pos, width=edge_widths, alpha=0.6, edge_color="gray", ax=ax)
    nx.draw_networkx_labels(G, pos, {n: n for n in G.nodes()}, font_size=10, ax=ax)

    ax.set_title("Module-Level Co-expression Network", fontsize=14, fontweight="bold")
    ax.axis("off")
    plt.tight_layout()

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"[绘图] 模块网络图 → {output_path}")

    plt.close()
    return fig


def plot_enrichment_heatmap(
    enrichment_df: pd.DataFrame,
    output_path: Optional[str] = None,
    max_features: int = 30,
    sig_df: Optional[pd.DataFrame] = None,
):
    """模块功能富集热图 (可选标记FDR显著性)"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    if enrichment_df.empty:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        print("[绘图] 富集表为空, 创建空白热图")
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, "No enrichment data\n(insufficient functional annotations)",
                ha="center", va="center", transform=ax.transAxes, fontsize=12)
        ax.set_title("Module Functional Enrichment (N/A)")
        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
        return fig

    # 取方差最大的特征
    top_feats = enrichment_df.std().nlargest(max_features).index
    data = enrichment_df[top_feats]

    # 构建显著性标注矩阵
    annot = None
    if sig_df is not None and not sig_df.empty:
        sig_features = set(sig_df[sig_df["p_adj"] < 0.05]["feature"])
        annot = pd.DataFrame("", index=data.index, columns=data.columns)
        for mod in data.index:
            for feat in data.columns:
                if feat in sig_features:
                    match = sig_df[(sig_df["module"] == mod) & (sig_df["feature"] == feat)]
                    if not match.empty:
                        p = match["p_adj"].values[0]
                        if p < 0.001:
                            annot.loc[mod, feat] = "***"
                        elif p < 0.01:
                            annot.loc[mod, feat] = "**"
                        elif p < 0.05:
                            annot.loc[mod, feat] = "*"

    fig, ax = plt.subplots(figsize=(14, max(4, len(data) * 0.5)))
    sns.heatmap(data, cmap="RdBu_r", center=1.0,
                annot=annot, fmt="", ax=ax,
                cbar_kws={"label": "Enrichment Fold"})
    ax.set_title("Module Functional Enrichment (* FDR<0.05, ** <0.01, *** <0.001)",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("Functional Feature")
    ax.set_ylabel("Module")
    plt.tight_layout()

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"[绘图] 富集热图 → {output_path}")

    plt.close()
    return fig


def generate_all_figures(
    umap_coords: np.ndarray,
    module_assignments: pd.DataFrame,
    adj_matrix: np.ndarray,
    gene_names: list,
    enrichment_df: pd.DataFrame,
    output_dir: str,
    sig_df: Optional[pd.DataFrame] = None,
):
    """生成全部图表"""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    plot_umap_embedding(umap_coords, module_assignments,
                        output_path=str(out / "embedding_umap.pdf"))
    plot_module_network(module_assignments, adj_matrix, gene_names,
                        output_path=str(out / "module_network.pdf"))
    plot_enrichment_heatmap(enrichment_df,
                            output_path=str(out / "enrichment_heatmap.pdf"),
                            sig_df=sig_df)
