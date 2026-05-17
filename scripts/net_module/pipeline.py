"""
Net 模块流水线 — 策略一: 基于功能共表达网络的群落组织原理解析

完整流程:
  1. 加载表达矩阵 + 功能注释
  2. 低丰度过滤 + 标准化
  3. 构建共表达网络 (Spearman 相关 + FDR)
  4. 构建功能特征向量 (COG + GO + KO, 均从 eggNOG 提取)
  5. GraphSAGE: 在图结构上传播功能特征 → 节点嵌入
  6. 模块发现: UMAP 降维 + 聚类
  7. 模块分析: 功能富集 + 桥梁基因 + 枢纽基因
  8. 可视化

设计模式 (通过 design 参数指定):
  - "single":     单组 → 构建一张网络 → 发现功能模块
  - "comparison": 两组比较 → 各组独立建网 → 比较模块结构
  - "timeseries": 时间序列 → 滑动窗口建网 → 追踪模块演化
"""

import sys
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))

# 复用现有的预处理和网络构建
from temporal.preprocessing import preprocess
from temporal.simulate_data import simulate_expression

# 新模块
from net_module.functional_features import build_functional_features
from net_module.graphsage import train_graphsage
from net_module.modules import run_module_analysis
from net_module.visualize import generate_all_figures


def build_coexpression_network(timepoint_agg, timepoint_norm, metadata,
                               window_size=3, r_threshold=0.6, p_threshold=0.05):
    """
    构建共表达网络: Spearman 相关 + FDR 校正。

    非时间序列设计 (single 或 comparison) 直接用全局网络。
    时间序列设计用滑动窗口。
    """
    from scipy.stats import spearmanr
    from statsmodels.stats.multitest import multipletests

    data = timepoint_agg.values.T  # (n_genes, n_samples)
    n_genes = data.shape[0]
    n_samples = data.shape[1]

    # Spearman 相关 (上三角)
    corr = np.zeros((n_genes, n_genes))
    pval = np.ones((n_genes, n_genes))
    for i in range(n_genes):
        for j in range(i + 1, n_genes):
            r, p = spearmanr(data[i], data[j])
            corr[i, j] = corr[j, i] = r
            pval[i, j] = pval[j, i] = p
    np.fill_diagonal(corr, 1.0)
    np.fill_diagonal(pval, 0.0)

    # FDR 校正 + |r| 阈值
    upper_p = [pval[i, j] for i in range(n_genes) for j in range(i + 1, n_genes)]
    upper_idx = [(i, j) for i in range(n_genes) for j in range(i + 1, n_genes)]

    n_edges = 0
    adj = np.zeros((n_genes, n_genes))
    if upper_p:
        _, p_corrected, _, _ = multipletests(upper_p, alpha=p_threshold, method="fdr_bh")
        for k, (i, j) in enumerate(upper_idx):
            r = corr[i, j]
            if p_corrected[k] < p_threshold and abs(r) >= r_threshold:
                adj[i, j] = r
                adj[j, i] = r
                n_edges += 1

    n_pos = int((adj > 0).sum() / 2)
    n_neg = int((adj < 0).sum() / 2)
    print(f"[共表达网络] {n_genes} 节点, {n_edges} 边 (正{n_pos}, 负{n_neg}), "
          f"{n_samples} 样本")

    return {
        "adj_matrix": adj,
        "n_edges": n_edges,
        "n_pos_edges": n_pos,
        "n_neg_edges": n_neg,
        "species_list": list(timepoint_agg.columns),
    }


class NetPipeline:
    """策略一: 功能共表达网络分析流水线"""

    def __init__(self, config: dict):
        self.config = config

    def run_single(self, tpm_path: str, metadata_path: str,
                   eggnog_path: str = None):
        """
        单组设计: 一张全局网络 → 功能模块发现。

        返回: 模块分析结果字典
        """
        print("\n" + "=" * 60)
        print("  Net 模块 — 策略一: 功能共表达网络分析 (单组设计)")
        print("=" * 60)

        # ── 1. 预处理 ──
        print("\n[1/6] 数据预处理")
        pre = preprocess(tpm_path, metadata_path,
                         min_tpm=self.config.get("min_tpm", 10.0),
                         aggregate=True)

        # ── 2. 共表达网络 ──
        print("\n[2/6] 构建共表达网络")
        net = build_coexpression_network(
            pre["timepoint_agg"], pre["timepoint_norm"], pre["metadata"],
            r_threshold=self.config.get("r_threshold", 0.6),
        )

        # ── 3. 功能特征 ──
        print("\n[3/6] 构建功能特征向量")
        func_feats = build_functional_features(
            eggnog_path=eggnog_path,
            gene_list=pre["species_list"],
        )

        # ── 4. GraphSAGE ──
        print("\n[4/6] GraphSAGE 嵌入学习")
        embeddings = train_graphsage(
            adj_matrix=net["adj_matrix"],
            node_features=func_feats.values,
            embedding_dim=self.config.get("embedding_dim", 32),
            epochs=self.config.get("graphsage_epochs", 200),
            verbose=True,
        )

        # ── 5. 模块发现 ──
        print("\n[5/6] 功能模块发现")
        out_dir = self.config.get("output_dir", "results/network")
        mod_result = run_module_analysis(
            embeddings=embeddings,
            functional_features=func_feats,
            adj_matrix=net["adj_matrix"],
            gene_names=pre["species_list"],
            output_dir=str(Path(out_dir) / "functional_modules"),
            n_clusters=self.config.get("n_modules", None),
        )

        # ── 6. 可视化 ──
        print("\n[6/6] 生成可视化")
        fig_dir = str(Path(out_dir) / "figures")
        generate_all_figures(
            umap_coords=mod_result["umap_coords"],
            module_assignments=mod_result["module_assignments"],
            adj_matrix=net["adj_matrix"],
            gene_names=pre["species_list"],
            enrichment_df=mod_result["enrichment"],
            output_dir=fig_dir,
        )

        self._print_summary(net, mod_result, embeddings)
        return {"network": net, "embeddings": embeddings, **mod_result}

    def _print_summary(self, net, mod, embeddings):
        print("\n" + "=" * 60)
        print("  分析摘要")
        print("=" * 60)
        print(f"  共表达网络: {embeddings.shape[0]} 基因, {net['n_edges']} 边")
        n_mod = len(set(mod["module_assignments"]["module"]))
        print(f"  功能模块: {n_mod} 个")
        n_bridge = (mod["bridge_genes"]["bridge_score"] > 0.5).sum()
        print(f"  桥梁基因: {n_bridge} 个 (bridge_score > 0.5)")
        print(f"  枢纽基因: {len(mod['hub_genes'])} 个")
        if not mod["top_terms"].empty:
            print(f"  显著富集功能项: {len(mod['top_terms'])} 个")
        print(f"  输出: {self.config.get('output_dir', 'results/network')}/")


def main():
    parser = argparse.ArgumentParser(description="Net模块: 功能共表达网络分析")
    parser.add_argument("--tpm", required=True, help="TPM 表达矩阵")
    parser.add_argument("--metadata", required=True, help="样本元数据")
    parser.add_argument("--eggnog", help="eggNOG 注释文件 (含 COG+GO+KEGG_ko 列)")
    parser.add_argument("--out_dir", default="results/network")
    parser.add_argument("--design", choices=["single", "comparison", "timeseries"],
                        default="single")
    parser.add_argument("--r_threshold", type=float, default=0.6)
    parser.add_argument("--embedding_dim", type=int, default=32)
    parser.add_argument("--n_modules", type=int, default=None)
    parser.add_argument("--simulate", action="store_true",
                        help="使用模拟数据运行 (无功能注释时)")
    args = parser.parse_args()

    config = {
        "min_tpm": 10.0,
        "r_threshold": args.r_threshold,
        "embedding_dim": args.embedding_dim,
        "graphsage_epochs": 200,
        "output_dir": args.out_dir,
        "n_modules": args.n_modules,
    }

    if args.simulate:
        print(">>> 使用模拟数据 (无功能注释, 将用随机特征代替)")
        species_table, metadata = simulate_expression(seed=42)
        sim_dir = Path(args.out_dir) / "simulated"
        sim_dir.mkdir(parents=True, exist_ok=True)
        species_table.to_csv(sim_dir / "species_table.csv")
        metadata.to_csv(sim_dir / "metadata.csv", index=False)
        args.tpm = str(sim_dir / "species_table.csv")
        args.metadata = str(sim_dir / "metadata.csv")

        # 生成模拟 eggNOG 格式的注释文件 (gene → COG_category 列)
        n_genes = species_table.shape[1]
        gene_names = list(species_table.columns)

        # 随机分配 COG 字母
        rng = np.random.default_rng(42)
        cog_letters = rng.choice(list("ABCDEFGHIJKLMNOPQRS"), size=n_genes, replace=True)

        # 随机选择 GO terms (让不同基因有不同组合)
        go_options = ["GO:0008150", "GO:0003674", "GO:0005575"]
        go_col = []
        for _ in range(n_genes):
            n_go = rng.integers(0, 4)
            selected = list(rng.choice(go_options, size=min(n_go, len(go_options)), replace=False))
            go_col.append(",".join(selected) if selected else "-")
        mock_eggnog = pd.DataFrame({
            "COG_category": cog_letters,
            "GOs": go_col,
        }, index=gene_names)
        mock_eggnog.index.name = "query"

        mock_eggnog_path = sim_dir / "mock_eggnog_annotations.tsv"
        mock_eggnog.to_csv(mock_eggnog_path, sep="\t")
        args.eggnog = str(mock_eggnog_path)
        print(f"  模拟 eggNOG 注释: {n_genes}基因, "
              f"{mock_eggnog['COG_category'].nunique()} 种 COG 类别")
        print(f"  ⚠ 随机注释仅供调试, 真实分析请提供 eggNOG 注释")

    pipe = NetPipeline(config)

    if args.design == "single":
        pipe.run_single(
            tpm_path=args.tpm,
            metadata_path=args.metadata,
            eggnog_path=args.eggnog,
        )
    else:
        print(f"设计模式 '{args.design}' 暂未实现, 请使用 'single'")


if __name__ == "__main__":
    main()
