#!/usr/bin/env python3
"""
Net模块 Rule 5 - 功能模块发现

从 GraphSAGE 嵌入出发: UMAP降维 → 聚类 → 模块功能富集分析 → 桥梁/枢纽基因

用法:
  python scripts/module_detection.py \
      --embeddings results/network/graphsage_embeddings.tsv \
      --adj_matrix results/network/coexpression_adjacency.npz \
      --functional_features results/network/functional_features.tsv \
      --out_dir results/network \
      --n_modules 8
"""

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))

import numpy as np
import pandas as pd
from net_module.modules import run_module_analysis


def main():
    parser = argparse.ArgumentParser(description="Net模块: 功能模块发现")
    parser.add_argument("--embeddings", required=True, help="GraphSAGE 嵌入矩阵 (TSV)")
    parser.add_argument("--adj_matrix", required=True, help="共表达网络邻接矩阵 (.npz)")
    parser.add_argument("--functional_features", required=True, help="功能特征矩阵 (TSV)")
    parser.add_argument("--out_dir", required=True, help="输出目录")
    parser.add_argument("--n_modules", type=int, default=None,
                        help="模块数量 (None=自动选择)")
    parser.add_argument("--min_cluster_size", type=int, default=5)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)

    # 加载数据
    emb = pd.read_csv(args.embeddings, sep="\t", index_col=0)
    func_feats = pd.read_csv(args.functional_features, sep="\t", index_col=0)

    adj_path = Path(args.adj_matrix)
    if adj_path.suffix == ".npz":
        adj = np.load(adj_path)["adj"]
    elif adj_path.suffix == ".npy":
        adj = np.load(adj_path)
    else:
        adj = pd.read_csv(adj_path, sep="\t", index_col=0).values

    gene_names = list(emb.index)

    print(f"[输入] 嵌入: {emb.shape}, 功能特征: {func_feats.shape}, "
          f"邻接: {adj.shape}, 基因数: {len(gene_names)}")

    # 运行模块分析
    result = run_module_analysis(
        embeddings=emb.values.astype(np.float32),
        functional_features=func_feats,
        adj_matrix=adj,
        gene_names=gene_names,
        output_dir=str(out_dir / "functional_modules"),
        n_clusters=args.n_modules,
        min_cluster_size=args.min_cluster_size,
    )

    # 保存 UMAP 坐标
    umap_df = pd.DataFrame(
        result["umap_coords"],
        index=gene_names,
        columns=["UMAP1", "UMAP2"],
    )
    umap_df.to_csv(out_dir / "functional_modules" / "umap_coords.tsv", sep="\t")

    print(f"\n完成: {len(set(result['module_assignments']['module']))} 个功能模块")
    print(result["module_assignments"]["module"].value_counts().to_string())


if __name__ == "__main__":
    main()
