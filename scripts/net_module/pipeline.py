"""
Net 模块流水线 — 策略一: 基于功能共表达网络的群落组织原理解析

完整流程 (run_single, 旧版):
  1. 加载表达矩阵 + 功能注释
  2. 低丰度过滤 + 标准化
  3. 构建共表达网络 (Spearman 相关 + FDR)
  4. 构建功能特征向量 (COG + GO + KO, 均从 eggNOG 提取)
  5. GraphSAGE: 在图结构上传播功能特征 → 节点嵌入
  6. 模块发现: UMAP 降维 + 聚类
  7. 模块分析: 功能富集 + 桥梁基因 + 枢纽基因
  8. 可视化

完整流程 (run_dual, 新版 — 双轨过滤 + 双模式注释):
  1. 基础过滤 (≥2样本 TPM>0 AND mean TPM≥1)
  2. Track A: 全基因 → 方差 top2500 → eggNOG HMM + Pfam → Feature A
  3. Track B: CDS → 方差 top2500 → eggNOG HMM + Pfam → Feature B
               CDS 全部 → eggNOG Diamond + Pfam → Feature C (背景)
  4. 用 all_hvg TPM 构建共表达网络
  5. GraphSAGE (Feature A) → 嵌入
  6. 模块发现 (UMAP + K-means)
  7. 富集分析 (Feature B 前景, Feature C 背景) + 桥梁/枢纽基因
  8. 可视化 (UMAP + 网络图 + 热图)

设计模式 (通过 design 参数指定):
  - "single":     单组 → 构建一张网络 → 发现功能模块 (旧版)
  - "dual":       双轨 → 双轨过滤 + 双模式注释 (新版)
  - "comparison": 两组比较 → 各组独立建网 → 比较模块结构
  - "timeseries": 时间序列 → 滑动窗口建网 → 追踪模块演化
"""

import sys
import argparse
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))

# 复用现有的预处理和网络构建
from temporal.preprocessing import (preprocess, load_data, robust_zscore,
                                     aggregate_by_timepoint,
                                     basic_filter, load_cds_genes,
                                     variance_filter, two_track_filter)
from temporal.simulate_data import simulate_expression

# 新模块
from net_module.functional_features import build_functional_features
from net_module.graphsage import train_graphsage
from net_module.modules import run_module_analysis
from net_module.visualize import generate_all_figures


def build_coexpression_network(timepoint_agg, timepoint_norm, metadata,
                               window_size=3, r_threshold=None, p_threshold=None):
    """
    构建共表达网络: Spearman 相关 + 软加权 (|r|^β, β 自动选择)。

    非时间序列设计 (single 或 comparison) 直接用全局网络。
    时间序列设计用滑动窗口。
    """
    from scipy.stats import spearmanr
    from temporal.network import _select_beta, _soft_weight

    data = timepoint_agg.values.T  # (n_genes, n_samples)
    n_genes = data.shape[0]
    n_samples = data.shape[1]

    # Spearman 相关
    corr = np.zeros((n_genes, n_genes))
    for i in range(n_genes):
        for j in range(i + 1, n_genes):
            r, _ = spearmanr(data[i], data[j])
            corr[i, j] = corr[j, i] = r
    np.fill_diagonal(corr, 1.0)

    # 软加权
    beta, r2, slope = _select_beta(corr)
    adj, adj_pos, adj_neg = _soft_weight(corr, beta, sparsify_pct=0.5)

    n_edges = int((adj != 0).sum() / 2)
    n_pos = int((adj_pos > 0).sum() / 2)
    n_neg = int((adj_neg > 0).sum() / 2)
    print(f"[共表达网络] {n_genes} 节点, β={beta}, {n_edges} 边 (正{n_pos}, 负{n_neg}), "
          f"{n_samples} 样本")

    return {
        "adj_matrix": adj,
        "adj_pos": adj_pos,
        "adj_neg": adj_neg,
        "corr_matrix": corr,
        "beta": beta,
        "scale_free_r2": r2,
        "n_edges": n_edges,
        "n_pos_edges": n_pos,
        "n_neg_edges": n_neg,
        "species_list": list(timepoint_agg.columns),
    }


# ══════════════════════════════════════════════════════════════
# 工具函数
# ══════════════════════════════════════════════════════════════

def _extract_fasta(fasta_path: str, gene_ids: list, output_path: str,
                   label: str = ""):
    """从 FASTA 文件中提取指定基因的序列"""
    target = set(gene_ids)
    written = 0
    with open(fasta_path) as fin, open(output_path, "w") as fout:
        keep = False
        for line in fin:
            if line.startswith(">"):
                seq_id = line[1:].split()[0]
                keep = seq_id in target
                if keep:
                    written += 1
            if keep:
                fout.write(line)
    pct = written / max(len(target), 1) * 100
    tag = f"[{label}] " if label else ""
    print(f"  [FASTA] {tag}提取 {written}/{len(target)} ({pct:.0f}%) 条序列 → {output_path}")
    if pct < 50:
        print(f"  ⚠ 警告: {label}匹配率仅 {pct:.0f}%，请检查基因 ID 格式是否一致")


def _run_eggnog(mode: str, faa_path: str, out_prefix: str,
                data_dir: str, threads: int, scripts_dir: str):
    """调用 run_eggnog.sh"""
    out_prefix_tsv = out_prefix + (".tsv" if not out_prefix.endswith(".tsv") else "")
    if Path(out_prefix_tsv).exists() and Path(out_prefix_tsv).stat().st_size > 0:
        print(f"  [eggNOG] 跳过 (已存在): {out_prefix_tsv}")
        return
    script = str(Path(scripts_dir) / "run_eggnog.sh")
    cmd = ["bash", script, mode, faa_path, out_prefix, data_dir, str(threads)]
    print(f"  [eggNOG] 运行: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def _run_pfam(faa_path: str, out_prefix: str, pfam_db: str,
              threads: int, scripts_dir: str):
    """调用 run_pfam.sh"""
    domtbl_path = out_prefix + ".pfam.domtbl"
    if Path(domtbl_path).exists() and Path(domtbl_path).stat().st_size > 0:
        print(f"  [Pfam] 跳过 (已存在): {domtbl_path}")
        return domtbl_path
    script = str(Path(scripts_dir) / "run_pfam.sh")
    cmd = ["bash", script, faa_path, out_prefix, pfam_db, str(threads)]
    print(f"  [Pfam] 运行: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    return domtbl_path


def _check_faa(faa_path, label=""):
    """检查提取的 FASTA 文件有效性"""
    p = Path(faa_path)
    if not p.exists() or p.stat().st_size == 0:
        print(f"  ❌ [{label}] FASTA 文件为空或不存在: {faa_path}")
        return False
    n_seq = 0
    with open(faa_path) as f:
        for line in f:
            if line.startswith(">"):
                n_seq += 1
    size_kb = p.stat().st_size / 1024
    print(f"  [{label}] FASTA: {n_seq} 条序列, {size_kb:.0f} KB")
    if n_seq == 0:
        print(f"  ❌ [{label}] 无有效序列, 注释将跳过")
    return n_seq > 0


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
            r_threshold=self.config.get("r_threshold", None),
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
            corr_matrix=net.get("corr_matrix"),
            beta=net.get("beta"),
        )

        self._print_summary(net, mod_result, embeddings)
        return {"network": net, "embeddings": embeddings, **mod_result}

    # ── 新版: 双轨流水线 ──

    def run_dual(self, tpm_path: str, metadata_path: str,
                 pangenome_aa: str = None,
                 pangenome_faa: str = None,
                 eggnog_data_dir: str = None,
                 pfam_db: str = None,
                 pfam_clan_tsv: str = None,
                 skip_annotation: bool = False,
                 eggnog_hvg_hmm: str = None,
                 eggnog_cds_hmm: str = None,
                 eggnog_cds_diamond: str = None,
                 pfam_hvg_domtbl: str = None,
                 pfam_cds_hvg_domtbl: str = None,
                 pfam_cds_all_domtbl: str = None,
                 threads: int = 4):
        """
        双轨流水线: 双轨基因过滤 + 双模式 eggNOG 注释 + Pfam 联合注释。

        Track A: 全基因 → HVG(2500) → eggNOG HMM + Pfam → Feature A
                 → 共表达网络 + GraphSAGE + 模块发现
        Track B: CDS → HVG(2500) → eggNOG HMM + Pfam → Feature B (富集前景)
                 CDS 全部 → eggNOG Diamond + Pfam → Feature C (富集背景)

        参数:
            skip_annotation: True 时跳过 eggNOG/Pfam 运行, 直接使用预计算的路径
            eggnog_*: 预计算的 eggNOG 注释路径 (skip_annotation=True 时使用)
            pfam_*:    预计算的 Pfam domtbl 路径
        """
        print("\n" + "=" * 60)
        print("  Net 模块 — 双轨过滤 + 双模式注释 (dual)")
        print("=" * 60)

        out_dir = Path(self.config.get("output_dir", "results/network"))
        out_dir.mkdir(parents=True, exist_ok=True)
        top_n = self.config.get("top_n", 2500)

        # ── Step 1: 加载数据 ──
        print("\n[1/8] 加载数据")
        meta = pd.read_csv(metadata_path)
        # TPM 矩阵自动检测方向 (gene×sample 或 sample×gene)
        tpm_raw = pd.read_csv(tpm_path, sep="\t", index_col=0)
        if len(set(tpm_raw.index) & set(meta["SampleID"])) > 0:
            tpm_gene_x_sample = tpm_raw.T  # sample×gene → gene×sample
        else:
            tpm_gene_x_sample = tpm_raw   # 已是 gene×sample
        print(f"[加载] TPM: {tpm_gene_x_sample.shape[0]}基因 × {tpm_gene_x_sample.shape[1]}样本")
        print(f"[加载] 元数据: {len(meta)}条, 字段={list(meta.columns)}")

        # ── Step 2: 双轨过滤 ──
        print("\n[2/8] 双轨基因过滤")
        if pangenome_aa is None:
            raise ValueError("run_dual 需要 --pangenome_aa 参数 (蛋白编码基因列表)")
        tracks = two_track_filter(tpm_gene_x_sample, pangenome_aa, top_n=top_n)

        # ── Step 2.5: 输入校验 ──
        print("\n[校验] 注释输入检查")
        self._validate_inputs(tpm_gene_x_sample, pangenome_aa, pangenome_faa,
                              pfam_db, pfam_clan_tsv, tracks)

        # ── Step 3: FASTA 提取 + 注释 ──
        print("\n[3/8] 基因注释 (eggNOG + Pfam)")
        annot_dir = out_dir / "annotations"
        annot_dir.mkdir(parents=True, exist_ok=True)

        if self.config.get("simulate", False):
            egg_hvg, egg_chvg, egg_cds = self._make_mock_annotations(tracks)
            pfam_hvg = pfam_chvg = pfam_cds = None
        elif skip_annotation:
            egg_hvg = eggnog_hvg_hmm
            egg_chvg = eggnog_cds_hmm
            egg_cds = eggnog_cds_diamond
            pfam_hvg = pfam_hvg_domtbl
            pfam_chvg = pfam_cds_hvg_domtbl
            pfam_cds = pfam_cds_all_domtbl
        else:
            if pangenome_faa is None:
                raise ValueError("需要 --pangenome_faa 进行序列提取和注释")
            scripts_dir = Path(__file__).resolve().parent.parent

            # 所有注释只对过滤后的子集运行, 不从原始文件全量跑
            # Track A: all_hvg (2500) → 从 pangenome.aa 提取 → eggNOG HMM + Pfam
            print("\n  --- Track A: all_hvg (HMM + Pfam) ---")
            print(f"  输入基因: {len(tracks['all_hvg'])} 个")
            faa_hvg = annot_dir / "all_hvg.faa"
            _extract_fasta(pangenome_faa, tracks["all_hvg"], faa_hvg, label="all_hvg")
            ok_hvg = _check_faa(faa_hvg, "all_hvg")
            egg_hvg = str(annot_dir / "all_hvg_eggnog_hmm") if ok_hvg else None
            pfam_hvg = str(annot_dir / "all_hvg.pfam.domtbl") if ok_hvg else None
            if ok_hvg:
                _run_eggnog("hmm", str(faa_hvg), egg_hvg, eggnog_data_dir, threads, scripts_dir)
                _run_pfam(str(faa_hvg), str(annot_dir / "all_hvg"), pfam_db, threads, scripts_dir)

            # Track B: coding_hvg (2500) → 从 pangenome.aa 提取 → eggNOG HMM + Pfam
            print("\n  --- Track B: coding_hvg (HMM + Pfam) ---")
            print(f"  输入基因: {len(tracks['coding_hvg'])} 个")
            faa_chvg = annot_dir / "coding_hvg.faa"
            _extract_fasta(pangenome_faa, tracks["coding_hvg"], faa_chvg, label="coding_hvg")
            ok_chvg = _check_faa(faa_chvg, "coding_hvg")
            egg_chvg = str(annot_dir / "coding_hvg_eggnog_hmm") if ok_chvg else None
            pfam_chvg = str(annot_dir / "coding_hvg.pfam.domtbl") if ok_chvg else None
            if ok_chvg:
                _run_eggnog("hmm", str(faa_chvg), egg_chvg, eggnog_data_dir, threads, scripts_dir)
                _run_pfam(str(faa_chvg), str(annot_dir / "coding_hvg"), pfam_db, threads, scripts_dir)

            # Track B: all_coding (60318) → 从 pangenome.aa 提取 → eggNOG Diamond + Pfam
            print("\n  --- Track B: all_coding (Diamond + Pfam) ---")
            print(f"  输入基因: {len(tracks['all_coding'])} 个")
            faa_cds = annot_dir / "all_coding.faa"
            _extract_fasta(pangenome_faa, tracks["all_coding"], faa_cds, label="all_coding")
            ok_cds = _check_faa(faa_cds, "all_coding")
            egg_cds = str(annot_dir / "all_coding_eggnog_diamond") if ok_cds else None
            pfam_cds = str(annot_dir / "all_coding.pfam.domtbl") if ok_cds else None
            if ok_cds:
                _run_eggnog("diamond", str(faa_cds), egg_cds, eggnog_data_dir, threads, scripts_dir)
                _run_pfam(str(faa_cds), str(annot_dir / "all_coding"), pfam_db, threads, scripts_dir)

        # ── Step 4: 构建功能特征 ──
        print("\n[4/8] 构建功能特征向量")

        def _resolve_eggnog_path(path_val):
            if path_val is None:
                return None
            p = str(path_val)
            return p + ".tsv" if not p.endswith(".tsv") else p

        # Feature A: all_hvg, HMM + Pfam → GraphSAGE 输入
        feat_a = build_functional_features(
            eggnog_path=_resolve_eggnog_path(egg_hvg),
            gene_list=tracks["all_hvg"],
            pfam_domtbl=pfam_hvg,
            pfam_clan_tsv=pfam_clan_tsv,
        )
        feat_a.to_csv(out_dir / "functional_features_A.tsv", sep="\t")

        # Feature B: coding_hvg, HMM + Pfam → 富集前景
        feat_b = build_functional_features(
            eggnog_path=_resolve_eggnog_path(egg_chvg),
            gene_list=tracks["coding_hvg"],
            pfam_domtbl=pfam_chvg,
            pfam_clan_tsv=pfam_clan_tsv,
            force_feature_cols=list(feat_a.columns),
        )
        feat_b.to_csv(out_dir / "functional_features_B.tsv", sep="\t")

        # Feature C: all_coding, Diamond + Pfam → 富集背景
        feat_c = build_functional_features(
            eggnog_path=_resolve_eggnog_path(egg_cds),
            gene_list=tracks["all_coding"],
            pfam_domtbl=pfam_cds,
            pfam_clan_tsv=pfam_clan_tsv,
            force_feature_cols=list(feat_a.columns),
        )
        feat_c.to_csv(out_dir / "functional_features_C_background.tsv", sep="\t")

        # ── Step 5: 共表达网络 (all_hvg TPM) ──
        print("\n[5/8] 构建共表达网络 (all_hvg)")
        tpm_hvg = tracks["tpm_all_hvg"].T  # sample × gene
        # 标准化 + 聚合
        tpm_norm = robust_zscore(tpm_hvg)
        meta_common = meta[meta["SampleID"].isin(tpm_norm.index)]
        tp_agg = aggregate_by_timepoint(tpm_hvg, meta_common)
        tp_norm = robust_zscore(tp_agg)

        net = build_coexpression_network(tp_agg, tp_norm, meta_common)

        # ── Step 6: GraphSAGE ──
        print("\n[6/8] GraphSAGE 嵌入学习 (Feature A)")
        embeddings = train_graphsage(
            adj_matrix=net["adj_matrix"],
            node_features=feat_a.values.astype(np.float32),
            embedding_dim=self.config.get("embedding_dim", 32),
            epochs=self.config.get("graphsage_epochs", 200),
            verbose=True,
        )
        # 保存嵌入
        emb_df = pd.DataFrame(embeddings, index=tracks["all_hvg"])
        emb_df.to_csv(out_dir / "graphsage_embeddings.tsv", sep="\t")

        # ── Step 7: 模块发现 + 富集分析 ──
        print("\n[7/8] 功能模块发现 + 富集分析")
        # 将 coding_hvg 的模块分配与 all_hvg 对齐
        # all_hvg 包含 coding 和 non-coding 基因
        # 富集分析: 前景 = Feature B (coding_hvg), 背景 = Feature C (all_coding)
        mod_result = run_module_analysis(
            embeddings=embeddings,
            functional_features=feat_b,  # Feature B: coding_hvg
            adj_matrix=net["adj_matrix"],
            gene_names=tracks["all_hvg"],
            output_dir=str(out_dir / "functional_modules"),
            n_clusters=self.config.get("n_modules", None),
            background_features=feat_c,  # Feature C: all_coding 背景
        )

        # ── Step 8: 可视化 ──
        print("\n[8/8] 生成可视化")
        fig_dir = str(out_dir / "figures")
        generate_all_figures(
            umap_coords=mod_result["umap_coords"],
            module_assignments=mod_result["module_assignments"],
            adj_matrix=net["adj_matrix"],
            gene_names=tracks["all_hvg"],
            enrichment_df=mod_result["enrichment"],
            output_dir=fig_dir,
            corr_matrix=net.get("corr_matrix"),
            beta=net.get("beta"),
            sig_df=mod_result.get("top_terms"),
        )

        self._print_summary_dual(net, mod_result, embeddings, tracks)
        return {
            "network": net,
            "embeddings": embeddings,
            "tracks": tracks,
            "features": {"A": feat_a, "B": feat_b, "C": feat_c},
            **mod_result,
        }

    def _make_mock_annotations(self, tracks: dict):
        """模拟模式: 生成三套 mock eggNOG 注释"""
        rng = np.random.default_rng(42)
        out_dir = Path(self.config.get("output_dir", "results/network")) / "annotations"
        out_dir.mkdir(parents=True, exist_ok=True)
        cog_opts = list("ABCDEFGHIJKLMNOPQRS")

        def _write_mock(gene_list, path, seed_off=0):
            if len(gene_list) == 0:
                return None
            rng_local = np.random.default_rng(42 + seed_off)
            df = pd.DataFrame({
                "COG_category": [rng_local.choice(cog_opts) for _ in gene_list],
                "GOs": [",".join(rng_local.choice(
                    ["GO:0008150", "GO:0003674", "GO:0005575", "-"],
                    size=rng_local.integers(0, 3), replace=False))
                    for _ in gene_list],
            }, index=gene_list)
            df.index.name = "query"
            df.to_csv(path, sep="\t")
            return str(path)

        egg_hvg = _write_mock(tracks["all_hvg"],
                              out_dir / "all_hvg_eggnog_hmm.tsv", 0)
        egg_chvg = _write_mock(tracks["coding_hvg"],
                               out_dir / "coding_hvg_eggnog_hmm.tsv", 1)
        egg_cds = _write_mock(tracks["all_coding"],
                              out_dir / "all_coding_eggnog_diamond.tsv", 2)
        print(f"  [模拟] 生成 mock eggNOG: {len(tracks['all_hvg'])}+"
              f"{len(tracks['coding_hvg'])}+{len(tracks['all_coding'])} 基因")

        return egg_hvg, egg_chvg, egg_cds

    def _validate_inputs(self, tpm, pangenome_aa, pangenome_faa,
                          pfam_db, pfam_clan_tsv, tracks):
        """校验所有输入文件, 报告匹配情况"""
        # 1. TPM vs pangenome.aa 重叠
        tpm_genes = set(tpm.index)
        cds = load_cds_genes(pangenome_aa)
        overlap = tpm_genes & cds
        print(f"  TPM基因: {len(tpm_genes)}, CDS基因: {len(cds)}, 交集: {len(overlap)}")

        # 2. FASTA 序列源
        if pangenome_faa:
            faa_genes = set()
            with open(pangenome_faa) as f:
                for line in f:
                    if line.startswith(">"):
                        faa_genes.add(line[1:].split()[0])
            print(f"  FASTA序列: {len(faa_genes)} 条")
            if len(faa_genes) > 100000:
                print(f"  ⚠ FASTA 序列数较大 ({len(faa_genes)}), 确认已去冗余 (应为 pangenome.aa)")
            # 检查与三个子集的预期匹配率
            for label, genes in [("all_hvg", tracks["all_hvg"]),
                                 ("coding_hvg", tracks["coding_hvg"]),
                                 ("all_coding", tracks["all_coding"])]:
                match = len(set(genes) & faa_genes)
                pct = match / max(len(genes), 1) * 100
                print(f"  {label}: {match}/{len(genes)} ({pct:.0f}%) 可在FASTA中找到")

        # 3. Pfam 数据库
        if pfam_db:
            pfam_exists = Path(pfam_db).exists()
            print(f"  Pfam DB: {'存在' if pfam_exists else '❌ 不存在'} ({pfam_db})")
        if pfam_clan_tsv:
            clan_exists = Path(pfam_clan_tsv).exists()
            print(f"  Pfam Clan TSV: {'存在' if clan_exists else '❌ 不存在'} ({pfam_clan_tsv})")

        # 4. 各子集大小检查
        print(f"  子集: all_hvg={len(tracks['all_hvg'])}  "
              f"coding_hvg={len(tracks['coding_hvg'])}  "
              f"all_coding={len(tracks['all_coding'])}")

    def _print_summary_dual(self, net, mod, embeddings, tracks):
        print("\n" + "=" * 60)
        print("  分析摘要 (双轨)")
        print("=" * 60)
        print(f"  基础过滤后: {len(tracks['genes_basic'])} 基因")
        print(f"  all_hvg:     {len(tracks['all_hvg'])} 基因 (建网+嵌入)")
        print(f"  coding_hvg:  {len(tracks['coding_hvg'])} 基因 (富集前景)")
        print(f"  all_coding:  {len(tracks['all_coding'])} 基因 (富集背景)")
        print(f"  共表达网络: {embeddings.shape[0]} 基因, {net['n_edges']} 边")
        n_mod = len(set(mod["module_assignments"]["module"]))
        print(f"  功能模块: {n_mod} 个")
        n_bridge = (mod["bridge_genes"]["bridge_score"] > 0.5).sum()
        print(f"  桥梁基因: {n_bridge} 个")
        print(f"  枢纽基因: {len(mod['hub_genes'])} 个")
        if not mod["top_terms"].empty:
            print(f"  显著富集功能项: {len(mod['top_terms'])} 个")
        print(f"  输出: {self.config.get('output_dir', 'results/network')}/")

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
    parser.add_argument("--eggnog", help="eggNOG 注释文件 (含 COG+GO+KEGG_ko 列, single 模式用)")
    parser.add_argument("--out_dir", default="results/network")
    parser.add_argument("--design", choices=["single", "dual", "comparison", "timeseries"],
                        default="single")
    parser.add_argument("--embedding_dim", type=int, default=32)
    parser.add_argument("--n_modules", type=int, default=None)
    parser.add_argument("--top_n", type=int, default=2500,
                        help="高变异基因数量 (dual 模式)")
    parser.add_argument("--simulate", action="store_true",
                        help="使用模拟数据运行")
    # dual 模式参数
    parser.add_argument("--pangenome_aa", help="pangenome.aa 路径 (CDS 列表)")
    parser.add_argument("--pangenome_faa", help="pangenome 氨基酸序列 (用于序列提取和注释)")
    parser.add_argument("--eggnog_data_dir", help="eggNOG 数据库目录")
    parser.add_argument("--pfam_db", help="Pfam HMM 数据库路径")
    parser.add_argument("--pfam_clan_tsv", help="Pfam clan 映射 TSV")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--skip_annotation", action="store_true",
                        help="跳过 eggNOG/Pfam 运行, 使用已有注释")
    # 预计算注释路径 (skip_annotation 时使用)
    parser.add_argument("--eggnog_hvg_hmm", help="all_hvg HMM eggNOG 路径")
    parser.add_argument("--eggnog_cds_hmm", help="coding_hvg HMM eggNOG 路径")
    parser.add_argument("--eggnog_cds_diamond", help="all_coding Diamond eggNOG 路径")
    parser.add_argument("--pfam_hvg_domtbl", help="all_hvg Pfam domtbl 路径")
    parser.add_argument("--pfam_cds_hvg_domtbl", help="coding_hvg Pfam domtbl 路径")
    parser.add_argument("--pfam_cds_all_domtbl", help="all_coding Pfam domtbl 路径")
    args = parser.parse_args()

    config = {
        "min_tpm": 10.0,
        "embedding_dim": args.embedding_dim,
        "graphsage_epochs": 200,
        "output_dir": args.out_dir,
        "n_modules": args.n_modules,
        "top_n": args.top_n,
        "simulate": args.simulate,
    }

    if args.simulate:
        print(">>> 使用模拟数据")
        species_table, metadata = simulate_expression(seed=42)
        sim_dir = Path(args.out_dir) / "simulated"
        sim_dir.mkdir(parents=True, exist_ok=True)
        species_table.to_csv(sim_dir / "species_table.csv")
        metadata.to_csv(sim_dir / "metadata.csv", index=False)
        args.tpm = str(sim_dir / "species_table.csv")
        args.metadata = str(sim_dir / "metadata.csv")

        # 为 dual 模式生成模拟 pangenome.aa
        if args.design == "dual" and args.pangenome_aa is None:
            n_genes = species_table.shape[1]
            gene_names = list(species_table.columns)
            # 约 70% 的基因标记为 CDS
            rng = np.random.default_rng(42)
            n_cds = int(n_genes * 0.7)
            cds_genes = list(rng.choice(gene_names, size=n_cds, replace=False))
            mock_aa = sim_dir / "pangenome.aa"
            with open(mock_aa, "w") as f:
                for g in cds_genes:
                    f.write(f">{g}\nMOCKPROTEINSEQ\n")
            args.pangenome_aa = str(mock_aa)
            print(f"  模拟 pangenome.aa: {n_cds}/{n_genes} CDS 基因")

        # 为 single 模式生成 mock eggNOG
        if args.design == "single":
            n_genes = species_table.shape[1]
            gene_names = list(species_table.columns)
            rng = np.random.default_rng(42)
            mock_eggnog = pd.DataFrame({
                "COG_category": rng.choice(list("ABCDEFGHIJKLMNOPQRS"), size=n_genes),
                "GOs": [",".join(rng.choice(
                    ["GO:0008150", "GO:0003674", "GO:0005575", "-"],
                    size=rng.integers(0, 3), replace=False))
                    for _ in range(n_genes)],
            }, index=gene_names)
            mock_eggnog.index.name = "query"
            mock_eggnog_path = sim_dir / "mock_eggnog_annotations.tsv"
            mock_eggnog.to_csv(mock_eggnog_path, sep="\t")
            args.eggnog = str(mock_eggnog_path)

    pipe = NetPipeline(config)

    if args.design == "single":
        pipe.run_single(
            tpm_path=args.tpm,
            metadata_path=args.metadata,
            eggnog_path=args.eggnog,
        )
    elif args.design == "dual":
        pipe.run_dual(
            tpm_path=args.tpm,
            metadata_path=args.metadata,
            pangenome_aa=args.pangenome_aa,
            pangenome_faa=args.pangenome_faa,
            eggnog_data_dir=args.eggnog_data_dir,
            pfam_db=args.pfam_db,
            pfam_clan_tsv=args.pfam_clan_tsv,
            skip_annotation=args.skip_annotation,
            eggnog_hvg_hmm=args.eggnog_hvg_hmm,
            eggnog_cds_hmm=args.eggnog_cds_hmm,
            eggnog_cds_diamond=args.eggnog_cds_diamond,
            pfam_hvg_domtbl=args.pfam_hvg_domtbl,
            pfam_cds_hvg_domtbl=args.pfam_cds_hvg_domtbl,
            pfam_cds_all_domtbl=args.pfam_cds_all_domtbl,
            threads=args.threads,
        )
    else:
        print(f"设计模式 '{args.design}' 暂未实现, 使用 'single' 或 'dual'")


if __name__ == "__main__":
    main()
