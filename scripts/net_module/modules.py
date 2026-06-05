"""
功能模块发现与分析

基于 GraphSAGE 嵌入:
  1. UMAP 降维 → 观察嵌入空间的宏观结构
  2. HDBSCAN/K-means 聚类 → 发现功能模块（模块 = 嵌入空间中紧密聚集的基因群）
  3. 模块功能富集分析 → 每个模块富集了哪些 COG / GO / KO 类别？
  4. 桥梁基因识别 → 哪些基因连接了不同模块？
  5. 枢纽基因识别 → 哪些基因在模块内部高度中心？

输入:
  - embeddings:        (n_genes, d)  GraphSAGE 嵌入
  - functional_features: (n_genes, f) 功能特征矩阵 (用于模块富集分析)
  - adj_matrix:         (n, n)       共表达网络邻接矩阵 (用于桥梁/枢纽识别)
  - gene_names:         基因/物种名称列表
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional
import warnings
warnings.filterwarnings("ignore")


def reduce_umap(
    embeddings: np.ndarray,
    n_components: int = 2,
    n_neighbors: int = 30,
    random_state: int = 42,
) -> np.ndarray:
    """UMAP 降维 → 2D 坐标 (用于可视化)"""
    try:
        import umap
        reducer = umap.UMAP(
            n_components=n_components,
            n_neighbors=min(n_neighbors, embeddings.shape[0] - 1),
            min_dist=0.3,
            metric="cosine",
            random_state=random_state,
        )
    except ImportError:
        from sklearn.decomposition import PCA
        reducer = PCA(n_components=n_components, random_state=random_state)

    coords = reducer.fit_transform(embeddings)
    print(f"[UMAP] {embeddings.shape[0]} 个基因 → {n_components}D, "
          f"坐标范围: [{coords[:,0].min():.2f}, {coords[:,0].max():.2f}]")
    return coords


def cluster_embeddings(
    embeddings: np.ndarray,
    gene_names: list,
    min_cluster_size: int = 5,
    method: str = "kmeans",
    n_clusters: Optional[int] = None,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    对嵌入向量聚类, 发现功能模块。

    参数:
        method: "kmeans" (需要指定 n_clusters) 或 "hdbscan" (自动确定)
        n_clusters: K-means 的 K 值。None 时自动选择 (silhouette 最优)

    返回:
        assignments: DataFrame, 列 = [gene, module, is_core]
    """
    n = embeddings.shape[0]

    if method == "hdbscan":
        try:
            import hdbscan
            clusterer = hdbscan.HDBSCAN(
                min_cluster_size=min_cluster_size,
                min_samples=3,
                metric="euclidean",
            )
            labels = clusterer.fit_predict(embeddings)
            labels += 1  # -1 (噪声) → 0, 其余 +1
        except ImportError:
            print("[聚类] hdbscan 未安装, 使用 K-means")
            method = "kmeans"

    if method == "kmeans":
        from sklearn.cluster import KMeans
        from sklearn.metrics import silhouette_score

        if n_clusters is None:
            # 自动选 K (silhouette 最大)
            best_k, best_score = 2, -1
            for k in range(2, min(12, n // min_cluster_size + 1)):
                if k >= n:
                    continue
                km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
                labels_tmp = km.fit_predict(embeddings)
                unique_labels = set(labels_tmp)
                if len(unique_labels) < 2:
                    continue
                # 检查最小簇大小
                min_size = min(sum(labels_tmp == l) for l in unique_labels)
                if min_size < min_cluster_size:
                    continue
                sil = silhouette_score(embeddings, labels_tmp)
                if sil > best_score:
                    best_score, best_k = sil, k
            # 兜底: 如果 auto-select 失败, 用默认值
            if best_k == 2 and best_score < 0:
                best_k = 3
            n_clusters = best_k if best_k >= 2 else 3
            print(f"[聚类] 自动选择 K={n_clusters} (silhouette={best_score:.4f})")

        kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=20)
        labels = kmeans.fit_predict(embeddings)

    df = pd.DataFrame({
        "gene": gene_names,
        "module": labels,
    })

    n_modules = len(set(labels)) - (1 if -1 in labels or 0 in labels else 0)
    # 如果是 kmeans, 移除空标签 (-1 happens with hdbscan)
    unique_modules = sorted(set(labels))
    print(f"[聚类] 发现 {len(unique_modules)} 个模块: "
          f"{dict(zip(*np.unique(labels, return_counts=True)))}")

    return df


def module_enrichment(
    module_assignments: pd.DataFrame,
    functional_features: pd.DataFrame,
    top_n_terms: int = 5,
    alpha: float = 0.05,
    background_features: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    对每个模块做功能富集分析。

    方法: Mann-Whitney U test比较模块内外的功能特征分布差异,
          FDR校正 (Benjamini-Hochberg) 多重检验。
          同时计算fold-change = mod_mean / (bg_mean + 1e-6)。

    参数:
        module_assignments: 基因→模块映射, 列=[gene, module]
        functional_features: 前景基因的功能特征矩阵 (n_genes_fg, f)
        top_n_terms: 每个模块报告的 top 显著项数
        alpha: FDR 显著性阈值
        background_features: 外部背景基因的功能特征矩阵 (n_genes_bg, f)。
                             为 None 时用模块外基因作为背景（原行为）。
                             传入时使用该矩阵的全部基因作为统一背景。

    返回:
        enrichment: (n_modules × n_features) 的 fold-change 表
        top_terms:  每个模块的 top_n 个显著富集功能项 (含 p 值)
    """
    from scipy.stats import mannwhitneyu
    from statsmodels.stats.multitest import multipletests

    genes = list(functional_features.index)
    feat_mat = functional_features.values.astype(float)
    feat_names = list(functional_features.columns)

    assign = module_assignments.set_index("gene")
    modules = sorted([m for m in assign["module"].unique() if m >= 0])

    enrichment_rows = []
    top_terms_data = []

    # ── 背景特征: 可以外部指定 ──
    if background_features is not None:
        bg_feat_mat = background_features.values.astype(float)
        bg_feat_names = list(background_features.columns)
        # 确保前景和背景特征列对齐
        if bg_feat_names != feat_names:
            # 取交集列
            common_cols = [c for c in feat_names if c in bg_feat_names]
            feat_names_use = common_cols
            print(f"[富集] 外部背景: {background_features.shape[0]}基因, "
                  f"列对齐 {len(feat_names)}→{len(common_cols)}")
        else:
            feat_names_use = feat_names
            print(f"[富集] 外部背景: {background_features.shape[0]}基因, "
                  f"列名完全对齐 ({len(feat_names)}维)")
        use_external_bg = True
    else:
        bg_feat_mat = feat_mat
        bg_feat_names = feat_names
        feat_names_use = feat_names
        use_external_bg = False

    for mod in modules:
        mod_genes = [g for g in assign.index
                     if g in genes and assign.loc[g, "module"] == mod]

        if len(mod_genes) < 3:
            continue

        mod_idx = [list(genes).index(g) for g in mod_genes if g in genes]

        if use_external_bg:
            # 外部背景: 取所有背景基因
            bg_idx = list(range(len(bg_feat_mat)))
            bg_mean_text = "external_all"
        else:
            # 默认: 模块外基因作为背景
            bg_genes = [g for g in assign.index
                        if g in genes and assign.loc[g, "module"] != mod]
            bg_idx = [list(genes).index(g) for g in bg_genes if g in genes]
            bg_mean_text = "other_modules"

        if len(mod_idx) < 3 or len(bg_idx) < 3:
            continue

        mod_values = feat_mat[mod_idx]
        # 取通过列对齐后实际使用的列索引
        if feat_names_use != feat_names:
            feat_col_idx = [list(feat_names).index(c) for c in feat_names_use]
            mod_values = mod_values[:, feat_col_idx]
            bg_all = bg_feat_mat[:, feat_col_idx]
        else:
            bg_all = bg_feat_mat
        bg_values = bg_all[bg_idx]

        mod_mean = mod_values.mean(axis=0)
        bg_mean = bg_values.mean(axis=0)

        # Fold-change
        enrichment = np.where(bg_mean > 1e-6, mod_mean / (bg_mean + 1e-6), mod_mean)
        enrichment = np.nan_to_num(enrichment, nan=0.0)

        # Mann-Whitney U test for each feature dimension
        n_feat = len(feat_names_use)
        p_values = np.ones(n_feat)
        for i in range(n_feat):
            mv = mod_values[:, i]
            bv = bg_values[:, i]
            if (np.std(mv) == 0 and np.std(bv) == 0 and mv[0] == bv[0]):
                p_values[i] = 1.0
            else:
                try:
                    _, p = mannwhitneyu(
                        mod_values[:, i], bg_values[:, i],
                        alternative="two-sided"
                    )
                    p_values[i] = p
                except Exception:
                    p_values[i] = 1.0

        # FDR correction across all features for this module
        _, p_corrected, _, _ = multipletests(
            p_values, alpha=alpha, method="fdr_bh"
        )

        row = {"module": mod}
        row.update({feat_names_use[i]: enrichment[i] for i in range(n_feat)})
        enrichment_rows.append(row)

        # Top-N: sort by abs log2 fold-change, report if FDR significant
        sorted_idx = np.argsort(np.abs(np.log2(np.clip(enrichment, 1e-6, None))))[::-1]
        rank = 0
        for idx in sorted_idx:
            if rank >= top_n_terms * 2:
                break
            if p_corrected[idx] < alpha:
                rank += 1
                top_terms_data.append({
                    "module": mod,
                    "rank": rank,
                    "feature": feat_names_use[idx],
                    "fold_change": round(enrichment[idx], 2),
                    "p_value": round(float(p_values[idx]), 4),
                    "p_adj": round(float(p_corrected[idx]), 4),
                    "module_mean": round(mod_mean[idx], 3),
                    "background_mean": round(bg_mean[idx], 3),
                })
                if rank >= top_n_terms:
                    break

    enrichment_df = pd.DataFrame(enrichment_rows).set_index("module") \
        if enrichment_rows else pd.DataFrame()

    top_df = pd.DataFrame(top_terms_data) if top_terms_data else pd.DataFrame()

    n_sig = len(set(top_df["feature"]) if not top_df.empty else [])
    print(f"[富集] {len(enrichment_rows)} 个模块, "
          f"{len(top_terms_data)} 个显著富集项 "
          f"(Mann-Whitney U + FDR α={alpha})")

    if not top_df.empty:
        print(top_df.head(10).to_string(index=False))

    return enrichment_df, top_df


def identify_bridge_genes(
    module_assignments: pd.DataFrame,
    adj_matrix: np.ndarray,
    gene_names: list,
    top_k: int = 20,
) -> pd.DataFrame:
    """
    识别桥梁基因: 连接不同模块的高边权基因。

    桥梁分数 = 连接其他模块的边的总权重 / 总度
    """
    gene_to_idx = {g: i for i, g in enumerate(gene_names)}
    assign = module_assignments.set_index("gene")

    bridge_scores = []
    for gene in gene_names:
        if gene not in gene_to_idx or gene not in assign.index:
            continue
        i = gene_to_idx[gene]
        my_mod = assign.loc[gene, "module"]
        if my_mod < 0:
            continue

        neighbors = np.where(adj_matrix[i] != 0)[0]
        if len(neighbors) == 0:
            continue

        cross_edges = 0
        cross_weight = 0.0
        total_weight = 0.0
        for j in neighbors:
            nj = gene_names[j]
            if nj in assign.index:
                w = abs(adj_matrix[i, j])
                total_weight += w
                if assign.loc[nj, "module"] != my_mod:
                    cross_edges += 1
                    cross_weight += w

        if total_weight > 0:
            bridge_scores.append({
                "gene": gene,
                "module": my_mod,
                "degree": len(neighbors),
                "cross_module_edges": cross_edges,
                "cross_weight": cross_weight,
                "bridge_score": cross_weight / total_weight,
            })

    df = pd.DataFrame(bridge_scores).sort_values("bridge_score", ascending=False)
    print(f"[桥梁基因] 识别 {len(df)} 个基因, top-{top_k}:")
    print(df.head(top_k)[["gene", "module", "bridge_score", "cross_module_edges"]].to_string(index=False))

    return df


def identify_hub_genes(
    adj_matrix: np.ndarray,
    gene_names: list,
    top_k: int = 20,
) -> pd.DataFrame:
    """识别枢纽基因: 度最高的 top_k 个基因"""
    degrees = (adj_matrix != 0).sum(axis=1)
    top_idx = np.argsort(degrees)[::-1][:top_k]

    hubs = pd.DataFrame({
        "gene": [gene_names[i] for i in top_idx],
        "degree": [int(degrees[i]) for i in top_idx],
        "rank": range(1, top_k + 1),
    })

    print(f"[枢纽基因] top-{top_k}:")
    print(hubs.head(top_k).to_string(index=False))
    return hubs


def run_module_analysis(
    embeddings: np.ndarray,
    functional_features: pd.DataFrame,
    adj_matrix: np.ndarray,
    gene_names: list,
    output_dir: Optional[str] = None,
    n_clusters: Optional[int] = None,
    min_cluster_size: int = 5,
    background_features: Optional[pd.DataFrame] = None,
) -> dict:
    """
    完整的模块分析流水线。

    参数:
        background_features: 外部指定的背景功能特征 (n_genes_bg, f)。
                             为 None 时用模块外基因作为背景。

    返回字典:
      - umap_coords: UMAP 2D 坐标
      - module_assignments: 基因→模块映射
      - enrichment: 模块功能富集表
      - top_terms: 每个模块的 top 富集项
      - bridge_genes: 桥梁基因列表
      - hub_genes: 枢纽基因列表
    """
    out = Path(output_dir) if output_dir else None

    # Step 1: UMAP 降维
    umap_coords = reduce_umap(embeddings)

    # Step 2: 聚类
    assignments = cluster_embeddings(
        embeddings, gene_names,
        min_cluster_size=min_cluster_size,
        n_clusters=n_clusters,
    )

    # Step 3: 功能富集
    enrichment_df, top_terms = module_enrichment(
        assignments, functional_features,
        background_features=background_features,
    )

    # Step 4: 桥梁基因
    bridges = identify_bridge_genes(assignments, adj_matrix, gene_names)

    # Step 5: 枢纽基因
    hubs = identify_hub_genes(adj_matrix, gene_names)

    # 保存
    if out:
        out.mkdir(parents=True, exist_ok=True)
        assignments.to_csv(out / "module_assignments.tsv", sep="\t", index=False)
        enrichment_df.to_csv(out / "module_enrichment.tsv", sep="\t")
        top_terms.to_csv(out / "module_top_terms.tsv", sep="\t", index=False)
        bridges.to_csv(out / "bridge_genes.tsv", sep="\t", index=False)
        hubs.to_csv(out / "hub_genes.tsv", sep="\t", index=False)
        print(f"\n[保存] 分析结果 → {out}/")

    return {
        "umap_coords": umap_coords,
        "module_assignments": assignments,
        "enrichment": enrichment_df,
        "top_terms": top_terms,
        "bridge_genes": bridges,
        "hub_genes": hubs,
    }
