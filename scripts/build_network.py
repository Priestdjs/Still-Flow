#!/usr/bin/env python3
"""
Net模块 Rule 2 - 共表达网络构建 (软加权模式)

从过滤后的物种表构建 Spearman 相关网络。
软加权: adj = |r|^β, β 自动选择 (scale-free topology fit)。

用法:
  python scripts/build_network.py \
      --species_table results/network/species_table_filtered.tsv \
      --species_norm results/network/species_table_norm.tsv \
      --metadata data/metadata.csv \
      --tpm_raw results/genecatalog/gene_tpm_matrix_filtered.tsv \
      --out_dir results/network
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
    parser = argparse.ArgumentParser(description="Net模块: 共表达网络构建 (软加权)")
    parser.add_argument("--species_table", required=True, help="过滤后的聚合物种表")
    parser.add_argument("--species_norm", required=True, help="标准化后的物种表")
    parser.add_argument("--metadata", required=True, help="样本元数据CSV")
    parser.add_argument("--tpm_raw", required=True, help="原始TPM矩阵(含所有样本)")
    parser.add_argument("--out_dir", required=True, help="输出目录")
    parser.add_argument("--window_size", type=int, default=3)
    args = parser.parse_args()

    timepoint_agg = pd.read_csv(args.species_table, index_col=0, sep="\t")
    species_norm = pd.read_csv(args.species_norm, index_col=0, sep="\t")
    tpm_raw = pd.read_csv(args.tpm_raw, index_col=0, sep="\t")
    metadata = pd.read_csv(args.metadata)

    tpm_raw = tpm_raw.T
    tpm_raw.index.name = "SampleID"

    shared_species = [s for s in timepoint_agg.columns if s in tpm_raw.columns]
    tpm_filtered = tpm_raw[shared_species]

    from temporal.preprocessing import robust_zscore
    tpm_norm = robust_zscore(tpm_filtered)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 构建网络 (软加权)
    # 无 Timepoint 列或时间点不足 → 全局网络
    has_timepoints = "Timepoint" in metadata.columns
    if has_timepoints and timepoint_agg.shape[0] >= 6:
        networks = build_sliding_window_networks(
            timepoint_agg=timepoint_agg,
            normalized_table=tpm_norm,
            metadata=metadata,
            window_size=args.window_size,
        )
    else:
        print("[策略] 使用全局网络")
        networks = [build_global_network(tpm_norm)]

    # 保存网络 (pickle格式)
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
            "beta": net.get("beta", 6),
            "scale_free_r2": net.get("scale_free_r2", 0),
            "n_pos_edges": net["n_pos_edges"],
            "n_neg_edges": net["n_neg_edges"],
        })
    stats_df = pd.DataFrame(stats_rows)
    stats_df.to_csv(out_dir / "network_stats.tsv", sep="\t", index=False)

    # 保存最新窗口的邻接矩阵
    last_net = networks[-1]
    species_list = last_net["species_list"]

    # 主邻接矩阵 (带符号的软加权)
    np.savez(out_dir / "coexpression_adjacency.npz",
             adj=last_net["adj_matrix"],
             beta=last_net.get("beta", 6))

    # 正相关图邻接矩阵
    np.savez(out_dir / "coexpression_adjacency_pos.npz",
             adj=last_net["adj_pos"],
             beta=last_net.get("beta", 6))

    # 负相关图邻接矩阵
    np.savez(out_dir / "coexpression_adjacency_neg.npz",
             adj=last_net["adj_neg"],
             beta=last_net.get("beta", 6))

    # 保存相关矩阵 (用于可视化)
    np.savez(out_dir / "correlation_matrix.npz", corr=last_net["corr_matrix"])

    # GML 图 (用于可视化, 取带符号且有连接的边)
    import networkx as nx
    adj = last_net["adj_matrix"]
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

    # 网络构建报告
    print(f"\n{'='*60}")
    print(f"  网络构建完成: {len(networks)} 张网络")
    print(f"  β = {last_net.get('beta', 6)}")
    print(f"  scale-free R² = {last_net.get('scale_free_r2', 0):.4f}")
    print(f"  节点 = {len(species_list)}")
    print(f"  正边 = {last_net['n_pos_edges']:,}")
    print(f"  负边 = {last_net['n_neg_edges']:,}")
    print(f"{'='*60}")

    print(f"  产出:")
    print(f"    {out_dir}/networks.pkl")
    print(f"    {out_dir}/coexpression_adjacency.npz")
    print(f"    {out_dir}/coexpression_adjacency_pos.npz")
    print(f"    {out_dir}/coexpression_adjacency_neg.npz")
    print(f"    {out_dir}/correlation_matrix.npz")
    print(f"    {out_dir}/correlation_network.gml")
    print(f"    {out_dir}/network_stats.tsv")


if __name__ == "__main__":
    main()
