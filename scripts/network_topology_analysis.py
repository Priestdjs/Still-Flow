#!/usr/bin/env python3
"""
Net模块 Rule 6 - 功能模块总结 + 网络拓扑分析

汇总模块发现的结果, 生成摘要统计表。

用法:
  python scripts/network_topology_analysis.py \
      --module_assignments results/network/functional_modules/module_assignments.tsv \
      --enrichment results/network/functional_modules/module_enrichment.tsv \
      --bridge_genes results/network/functional_modules/bridge_genes.tsv \
      --hub_genes results/network/functional_modules/hub_genes.tsv \
      --adj_matrix results/network/coexpression_adjacency.npz \
      --out_dir results/network
"""

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description="Net模块: 模块拓扑分析")
    parser.add_argument("--module_assignments", required=True)
    parser.add_argument("--enrichment", required=True)
    parser.add_argument("--bridge_genes", required=True)
    parser.add_argument("--hub_genes", required=True)
    parser.add_argument("--adj_matrix", required=True)
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 加载
    assignments = pd.read_csv(args.module_assignments, sep="\t")
    enrichment = pd.read_csv(args.enrichment, sep="\t", index_col=0)
    bridges = pd.read_csv(args.bridge_genes, sep="\t")
    hubs = pd.read_csv(args.hub_genes, sep="\t")

    adj_path = Path(args.adj_matrix)
    if adj_path.suffix == ".npz":
        adj = np.load(adj_path)["adj"]
    else:
        adj = pd.read_csv(adj_path, sep="\t", index_col=0).values

    # ── 模块摘要 ──
    modules = sorted(assignments["module"].unique())
    summary_rows = []
    for mod in modules:
        mod_genes = assignments[assignments["module"] == mod]
        n = len(mod_genes)
        mod_bridges = bridges[bridges["module"] == mod]
        summary_rows.append({
            "module": mod,
            "n_genes": n,
            "n_bridge_genes_top20": len(mod_bridges.head(20)),
            "mean_bridge_score": round(mod_bridges["bridge_score"].mean(), 3) if len(mod_bridges) > 0 else 0,
        })

    summary = pd.DataFrame(summary_rows)

    # ── 网络级拓扑 ──
    n_edges = int((adj != 0).sum() / 2)
    n_nodes = adj.shape[0]
    density = (2 * n_edges) / (n_nodes * (n_nodes - 1)) if n_nodes > 1 else 0
    degrees = (adj != 0).sum(axis=1)

    topo = pd.DataFrame([{
        "n_nodes": n_nodes,
        "n_edges": n_edges,
        "density": round(density, 6),
        "avg_degree": round(float(degrees.mean()), 2),
        "max_degree": int(degrees.max()),
        "n_modules": len(modules),
        "n_bridge_genes": int((bridges["bridge_score"] > 0.5).sum()),
        "n_hub_genes": len(hubs),
    }])

    # ── 保存 ──
    summary.to_csv(out_dir / "module_summary.tsv", sep="\t", index=False)
    topo.to_csv(out_dir / "topology_analysis.tsv", sep="\t", index=False)
    topo.to_csv(out_dir / "network_stats.tsv", sep="\t", index=False)

    # 度分布
    deg_dist = pd.DataFrame({"degree": sorted(degrees, reverse=True)})
    deg_dist.to_csv(out_dir / "degree_distribution.tsv", sep="\t", index=False)

    # 关键基因 (枢纽 + 桥梁的并集, 取 top 30)
    bridge_top = bridges.head(15)[["gene", "module", "bridge_score"]].rename(
        columns={"bridge_score": "score"})
    bridge_top["type"] = "bridge"
    hub_top = hubs.head(15)[["gene", "degree"]].rename(columns={"degree": "score"})
    hub_top["type"] = "hub"
    hub_top["module"] = -1
    keystone = pd.concat([bridge_top, hub_top]).head(30)
    keystone.to_csv(out_dir / "keystone_species.tsv", sep="\t", index=False)

    print(f"\n=== 模块摘要 ===")
    print(summary.to_string(index=False))
    print(f"\n=== 网络拓扑 ===")
    print(topo.to_string(index=False))
    print(f"\n完成: 输出至 {out_dir}/")


if __name__ == "__main__":
    main()
