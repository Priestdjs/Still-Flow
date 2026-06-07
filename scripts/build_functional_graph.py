#!/usr/bin/env python3
"""
Net模块 Rule 3 - 功能特征构建 + GraphSAGE 嵌入学习

从上游 func 模块的 eggNOG 注释构建基因功能特征向量 (COG + GO + KO)，
在共表达网络上训练 GraphSAGE，生成"功能×结构"节点嵌入。

用法:
  python scripts/build_functional_graph.py \
      --eggnog results/annotation/eggnog/pangenome_annotations.tsv \
      --species_list results/network/species_table_filtered.tsv \
      --adj_matrix results/network/coexpression_adjacency.npz \
      --out_dir results/network \
      --embedding_dim 32
"""

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))

import numpy as np
import pandas as pd
from net_module.functional_features import build_functional_features
from net_module.graphsage import train_graphsage


def main():
    parser = argparse.ArgumentParser(description="Net模块: 功能图嵌入")
    parser.add_argument("--eggnog", help="eggNOG 注释文件 (TSV)")
    parser.add_argument("--pfam_domtbl", help="Pfam hmmscan domtbl 输出 (可选)")
    parser.add_argument("--pfam_clan_tsv", default="/home/heaven/references/pfam/Pfam-A.clans.tsv",
                        help="Pfam clan 映射文件")
    parser.add_argument("--species_list", required=True, help="聚合物种表")
    parser.add_argument("--adj_matrix", required=True, help="共表达网络邻接矩阵 (.npz)")
    parser.add_argument("--out_dir", required=True, help="输出目录")
    parser.add_argument("--embedding_dim", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--r_threshold", type=float, default=0.4,
                        help="Spearman 相关系数阈值 (回退建网时使用)")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. 获取基因列表 ──
    species_table = pd.read_csv(args.species_list, index_col=0,
                                 sep=None, engine="python")
    gene_list = list(species_table.columns)
    print(f"[输入] {len(gene_list)} 个基因/物种")

    # ── 2. 构建功能特征向量 ──
    print("\n>>> 构建功能特征向量")
    func_feats = build_functional_features(
        eggnog_path=args.eggnog,
        gene_list=gene_list,
        pfam_domtbl=args.pfam_domtbl,
        pfam_clan_tsv=args.pfam_clan_tsv,
    )
    func_feats.to_csv(out_dir / "functional_features.tsv", sep="\t")
    print(f"  功能特征: {func_feats.shape[0]}基因 × {func_feats.shape[1]}维")

    # ── 3. 加载 (或构建) 共表达网络 ──
    print("\n>>> 加载共表达网络")
    adj_path = Path(args.adj_matrix)
    if adj_path.suffix == ".npz":
        loaded = np.load(adj_path)
        adj = loaded["adj"]
    elif adj_path.suffix == ".npy":
        adj = np.load(adj_path)
    elif adj_path.suffix in (".tsv", ".txt"):
        adj = pd.read_csv(adj_path, sep="\t", index_col=0).values
    else:
        raise ValueError(f"不支持的邻接矩阵格式: {adj_path.suffix}")

    # 确保邻接矩阵与基因列表对齐
    if adj.shape[0] != len(gene_list):
        print(f"  ⚠ 邻接矩阵维度 ({adj.shape[0]}) 与基因列表 ({len(gene_list)}) 不匹配")
        print(f"  将根据物种表重新构建网络")
        # 从物种表构建网络
        from scipy.stats import spearmanr
        from statsmodels.stats.multitest import multipletests

        # 标准化
        from temporal.preprocessing import robust_zscore
        tp_norm = robust_zscore(species_table)

        # 转置: 样本×基因 → 基因×样本
        data = tp_norm.values.T  # n_genes × n_samples
        n = data.shape[0]
        adj = np.zeros((n, n))
        upper_p = []
        upper_idx = []

        for i in range(n):
            for j in range(i + 1, n):
                r, p = spearmanr(data[i], data[j])
                adj[i, j] = adj[j, i] = r
                upper_p.append(p)
                upper_idx.append((i, j))

        if upper_p:
            _, p_corr, _, _ = multipletests(upper_p, alpha=0.05, method="fdr_bh")
            for k, (i, j) in enumerate(upper_idx):
                if p_corr[k] >= 0.05 or abs(adj[i, j]) < args.r_threshold:
                    adj[i, j] = adj[j, i] = 0

        n_edges = int((adj != 0).sum() / 2)
        print(f"  重新构建完成: {n}节点 {n_edges}边")

    n_edges = int((adj != 0).sum() / 2)
    print(f"  邻接矩阵: {adj.shape[0]}节点, {n_edges}边")

    # ── 4. GraphSAGE ──
    print("\n>>> GraphSAGE 嵌入学习")
    embeddings = train_graphsage(
        adj_matrix=adj,
        node_features=func_feats.values.astype(np.float32),
        embedding_dim=args.embedding_dim,
        epochs=args.epochs,
        verbose=True,
    )

    # ── 5. 保存 ──
    emb_df = pd.DataFrame(
        embeddings,
        index=gene_list,
        columns=[f"GS_{i:03d}" for i in range(args.embedding_dim)],
    )
    emb_df.to_csv(out_dir / "graphsage_embeddings.tsv", sep="\t")
    np.savez(out_dir / "graphsage_embeddings.npz", embeddings=embeddings)

    print(f"\n完成: 嵌入 {embeddings.shape[0]}基因 × {embeddings.shape[1]}维")
    print(f"输出: {out_dir}/graphsage_embeddings.tsv")


if __name__ == "__main__":
    main()
