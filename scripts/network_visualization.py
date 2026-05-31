#!/usr/bin/env python3
"""
Net模块 Rule 7 - 功能模块可视化

产出:
  - embedding_umap.pdf:   嵌入空间的模块分布
  - module_network.pdf:   模块间关系网络
  - enrichment_heatmap.pdf: 模块功能富集热图
  - heatmap.pdf:          物种表达热图 (TPM)

用法:
  python scripts/network_visualization.py \
      --umap_coords results/network/functional_modules/umap_coords.tsv \
      --module_assignments results/network/functional_modules/module_assignments.tsv \
      --enrichment results/network/functional_modules/module_enrichment.tsv \
      --adj_matrix results/network/coexpression_adjacency.npz \
      --species_table results/network/species_table_filtered.tsv \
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
    parser = argparse.ArgumentParser(description="Net模块: 功能模块可视化")
    parser.add_argument("--umap_coords", required=True)
    parser.add_argument("--module_assignments", required=True)
    parser.add_argument("--enrichment", required=True)
    parser.add_argument("--adj_matrix", required=True)
    parser.add_argument("--species_table", help="物种表 (用于热图)")
    parser.add_argument("--eggnog", help="eggNOG 注释文件 (用于关键基因功能标签)")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--functional_features", help="功能特征矩阵 (筛选有注释基因)")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)

    # 加载
    umap_df = pd.read_csv(args.umap_coords, index_col=0, sep="\t")
    assignments = pd.read_csv(args.module_assignments, sep="\t")
    enrichment = pd.read_csv(args.enrichment, index_col=0, sep="\t") if Path(args.enrichment).exists() else pd.DataFrame()
    adj_path = Path(args.adj_matrix)
    if adj_path.suffix == ".npz":
        adj = np.load(adj_path)["adj"]
    else:
        adj = pd.read_csv(adj_path, index_col=0, sep="\t").values

    gene_names = list(umap_df.index)

    # 标记有注释的基因 (用于网络图标标签)
    annotated_set = set()
    if args.functional_features and Path(args.functional_features).exists():
        ff = pd.read_csv(args.functional_features, sep="\t", index_col=0)
        annotated_set = set(ff.index[ff.values.sum(axis=1) > 0])
        print(f"[可视化] 全部基因: {len(gene_names)}, 有注释: {len(annotated_set)} "
              f"({len(annotated_set)/len(gene_names)*100:.0f}%)")

    # 尝试读取显著性表格 (module_top_terms.tsv 含p值)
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
        annotated_set=annotated_set,
    )

    print(f"\n完成: 图表保存至 {fig_dir}/")
    for f in sorted(fig_dir.glob("*.pdf")):
        print(f"  {f.name}")


if __name__ == "__main__":
    main()
