#!/usr/bin/env python3
"""
Net模块 Rule 7 - 功能模块可视化 (软加权版本)

产出:
  - embedding_umap.pdf:     嵌入空间的模块分布
  - keystone_circos_gsage.pdf: 环形网络图 (边过滤: top 0.5% |r|, min |r|>0.4)
  - enrichment_heatmap.pdf: 模块功能富集热图
  - enrichment_dotplot.pdf: 气泡图

用法:
  python scripts/network_visualization.py \
      --umap_coords results/network/functional_modules/umap_coords.tsv \
      --module_assignments results/network/functional_modules/module_assignments.tsv \
      --enrichment results/network/functional_modules/module_enrichment.tsv \
      --adj_matrix results/network/coexpression_adjacency.npz \
      --out_dir results/network
"""

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))

import numpy as np
import pandas as pd
from net_module.visualize import generate_all_figures


def main():
    parser = argparse.ArgumentParser(description="Net模块: 功能模块可视化 (软加权)")
    parser.add_argument("--umap_coords", required=True)
    parser.add_argument("--module_assignments", required=True)
    parser.add_argument("--enrichment", required=True)
    parser.add_argument("--adj_matrix", required=True)
    parser.add_argument("--corr_matrix", help="Spearman 相关矩阵 (.npz, 用于边过滤)")
    parser.add_argument("--eggnog", help="eggNOG 注释文件 (用于关键基因功能标签)")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--functional_features", help="功能特征矩阵 (筛选有注释基因)")
    parser.add_argument("--edge_keep_pct", type=float, default=5.0,
                        help="边过滤: 正边保留 top N%% 最强 |r| (默认 5)")
    parser.add_argument("--edge_keep_pct_neg", type=float, default=5.0,
                        help="边过滤: 负边保留 top N%% 最强 |r| (默认 5)")
    parser.add_argument("--edge_min_r", type=float, default=0.4,
                        help="边过滤: 正边最低 |r| 阈值 (默认 0.4)")
    parser.add_argument("--edge_min_r_neg", type=float, default=0.2,
                        help="边过滤: 负边最低 |r| 阈值 (默认 0.2)")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)

    # 加载
    umap_df = pd.read_csv(args.umap_coords, index_col=0, sep="\t")
    assignments = pd.read_csv(args.module_assignments, sep="\t")
    enrichment = pd.read_csv(args.enrichment, index_col=0, sep="\t") \
        if Path(args.enrichment).exists() else pd.DataFrame()

    adj_path = Path(args.adj_matrix)
    if adj_path.suffix == ".npz":
        loaded = np.load(adj_path)
        adj = loaded["adj"]
        beta = int(loaded.get("beta", 6))
    else:
        adj = pd.read_csv(adj_path, index_col=0, sep="\t").values
        beta = None

    # 加载相关矩阵 (用于边过滤)
    corr_matrix = None
    if args.corr_matrix:
        corr_path = Path(args.corr_matrix)
        if corr_path.exists():
            if corr_path.suffix == ".npz":
                corr_matrix = np.load(corr_path)["corr"]
            else:
                corr_matrix = pd.read_csv(corr_path, index_col=0, sep="\t").values
            print(f"[可视化] 加载 Spearman 相关矩阵: {corr_matrix.shape}")

    gene_names = list(umap_df.index)

    # 标记有注释的基因
    annotated_set = set()
    if args.functional_features and Path(args.functional_features).exists():
        ff = pd.read_csv(args.functional_features, sep="\t", index_col=0)
        annotated_set = set(ff.index[ff.values.sum(axis=1) > 0])
        print(f"[可视化] 全部基因: {len(gene_names)}, 有注释: {len(annotated_set)}")

    # 显著性表格
    sig_path = Path(args.enrichment).parent / "module_top_terms.tsv"
    sig_df = None
    if sig_path.exists():
        try:
            sig_df = pd.read_csv(sig_path, sep="\t")
            if not sig_df.empty and "p_adj" in sig_df.columns:
                print(f"[可视化] 加载显著性表格: {sig_path} ({len(sig_df)}条)")
            else:
                sig_df = None
        except Exception:
            sig_df = None

    # 生成所有图表
    fig_dir = out_dir / "figures"
    generate_all_figures(
        umap_coords=umap_df.values,
        module_assignments=assignments,
        adj_matrix=adj,
        gene_names=gene_names,
        enrichment_df=enrichment,
        output_dir=str(fig_dir),
        sig_df=sig_df,
        eggnog_path=args.eggnog,
        corr_matrix=corr_matrix,
        beta=beta,
        edge_keep_pct=args.edge_keep_pct,
        edge_keep_pct_neg=args.edge_keep_pct_neg,
        edge_min_r=args.edge_min_r,
        edge_min_r_neg=args.edge_min_r_neg,
        annotated_set=annotated_set,
    )

    print(f"\n完成: 图表保存至 {fig_dir}/")
    for f in sorted(fig_dir.glob("*.pdf")):
        print(f"  {f.name}")


if __name__ == "__main__":
    main()
