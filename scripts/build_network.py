#!/usr/bin/env python3
"""
Net模块 Rule 2 - 滑动窗口相关网络构建

从过滤后的物种表构建一系列时间窗口网络。
每个窗口取连续 N 个时间点的样本，计算 Spearman 相关，
FDR 校正后保留 |r| > threshold 的边。

用法:
  python scripts/build_network.py \
      --species_table results/network/species_table_filtered.tsv \
      --species_norm results/network/species_table_norm.tsv \
      --metadata data/metadata.csv \
      --tpm_raw results/genecatalog/gene_tpm_matrix_filtered.tsv \
      --out_dir results/network \
      --window_size 3 --r_threshold 0.6
"""

import sys
import argparse
import pickle
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))

import numpy as np
import pandas as pd
from temporal.network import build_sliding_window_networks, build_global_network


def main():
    parser = argparse.ArgumentParser(description="Net模块: 滑动窗口网络构建")
    parser.add_argument("--species_table", required=True, help="过滤后的聚合物种表")
    parser.add_argument("--species_norm", required=True, help="标准化后的物种表")
    parser.add_argument("--metadata", required=True, help="样本元数据CSV")
    parser.add_argument("--tpm_raw", required=True, help="原始TPM矩阵(含所有样本)")
    parser.add_argument("--out_dir", required=True, help="输出目录")
    parser.add_argument("--window_size", type=int, default=3)
    parser.add_argument("--r_threshold", type=float, default=0.6)
    parser.add_argument("--p_threshold", type=float, default=0.05)
    args = parser.parse_args()

    # 加载数据 (上游func模块产出TSV格式)
    timepoint_agg = pd.read_csv(args.species_table, index_col=0, sep="\t")
    species_norm = pd.read_csv(args.species_norm, index_col=0, sep="\t")
    tpm_raw = pd.read_csv(args.tpm_raw, index_col=0, sep="\t")  # gene×sample
    metadata = pd.read_csv(args.metadata)

    # 转置: gene×sample → sample×gene (与prepare_network_input保持一致)
    tpm_raw = tpm_raw.T
    tpm_raw.index.name = "SampleID"

    # 对齐: 只取在物种过滤后保留的基因(列)
    shared_species = [s for s in timepoint_agg.columns if s in tpm_raw.columns]
    tpm_filtered = tpm_raw[shared_species]

    # 对样本级数据做同样的标准化
    from temporal.preprocessing import robust_zscore
    tpm_norm = robust_zscore(tpm_filtered)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 构建网络
    if timepoint_agg.shape[0] < 6:
        print("[策略] 时间点<6, 使用全局网络")
        networks = [build_global_network(
            tpm_norm,
            r_threshold=args.r_threshold,
            p_threshold=args.p_threshold,
        )]
    else:
        networks = build_sliding_window_networks(
            timepoint_agg=timepoint_agg,
            normalized_table=tpm_norm,
            metadata=metadata,
            window_size=args.window_size,
            r_threshold=args.r_threshold,
            p_threshold=args.p_threshold,
        )

    # 保存网络 (pickle格式, 保留完整矩阵)
    with open(out_dir / "networks.pkl", "wb") as f:
        pickle.dump(networks, f)

    # 保存网络摘要统计
    stats_rows = []
    for net in networks:
        stats_rows.append({
            "window_center": net["window_center"],
            "window_tps": ",".join(net["window_tps"]),
            "n_samples": net["n_samples"],
            "n_nodes": net["adj_matrix"].shape[0],
            "n_edges": net["n_edges"],
            "n_pos_edges": net["n_pos_edges"],
            "n_neg_edges": net["n_neg_edges"],
        })
    stats_df = pd.DataFrame(stats_rows)
    stats_df.to_csv(out_dir / "network_stats.tsv", sep="\t", index=False)

    # 保存最新窗口的邻接矩阵 (.npz格式, 供下游规则使用)
    last_net = networks[-1]
    adj = last_net["adj_matrix"]
    species_list = last_net["species_list"]
    np.savez(out_dir / "coexpression_adjacency.npz", adj=adj)

    # 保存最新窗口的邻接矩阵 (GML格式, 用于可视化)
    import networkx as nx

    G = nx.Graph()
    for i, name_i in enumerate(species_list):
        G.add_node(name_i)
    for i in range(len(species_list)):
        for j in range(i + 1, len(species_list)):
            w = adj[i, j]
            if w != 0:
                G.add_edge(species_list[i], species_list[j], weight=w,
                          sign="pos" if w > 0 else "neg")
    nx.write_gml(G, str(out_dir / "correlation_network.gml"))

    print(f"完成: {len(networks)} 张网络, 已保存至 {out_dir}/")
    print(f"  networks.pkl - 完整网络对象")
    print(f"  network_stats.tsv - 每张网络的摘要统计")
    print(f"  correlation_network.gml - 最后窗口的GML图")


if __name__ == "__main__":
    main()
