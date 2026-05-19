"""
功能特征构建 — 从 eggNOG 注释构建每个基因的功能特征向量

输入:
  - eggNOG 注释: gene → COG_category, GO_terms, KEGG_ko (KO编号), EC

输出:
  - 每个基因一个 d 维特征向量 (默认 34 维):
      COG 字母 (A-Z, 25类)        → 25 维 multihot
      GO 三大类 (BP/MF/CC) 的存在  →  3 维 binary
      KO 通路层级推断              →  6 维 binary
      GC 含量等基因组特征           →  可扩展

KO (KEGG Orthology) 编号从 eggNOG 的 KEGG_ko 列免费提取，
不依赖 KEGG 付费数据库。通路可视化可使用 R 包 SBGNview 或 pathview。
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional


# COG 功能字母 → 大类分组 (25 个字母, 某些已废弃)
COG_CATEGORIES = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
COG_TO_INDEX = {c: i for i, c in enumerate(COG_CATEGORIES)}


def _parse_eggnog_cog(cog_field: str) -> np.ndarray:
    """解析 eggNOG 的 COG_category 字段 → 25 维 multihot"""
    vec = np.zeros(len(COG_CATEGORIES), dtype=np.float32)
    if pd.isna(cog_field) or cog_field in ("-", "", "NA"):
        return vec
    for ch in str(cog_field).upper():
        if ch in COG_TO_INDEX:
            vec[COG_TO_INDEX[ch]] = 1.0
    return vec


def _parse_eggnog_go(go_field: str) -> np.ndarray:
    """解析 eggNOG 的 GO_terms 字段 → [has_BP, has_MF, has_CC]"""
    vec = np.zeros(3, dtype=np.float32)
    if pd.isna(go_field) or go_field in ("-", "", "NA"):
        return vec
    s = str(go_field)
    has_bp = any(t.startswith("GO:000") or "biological_process" in s.lower() for t in s.split(","))
    has_mf = any(t.startswith("GO:000") or "molecular_function" in s.lower() for t in s.split(","))
    has_cc = any(t.startswith("GO:000") or "cellular_component" in s.lower() for t in s.split(","))
    return np.array([float(has_bp), float(has_mf), float(has_cc)], dtype=np.float32)


def _parse_ko_hierarchy(ko_field: str) -> np.ndarray:
    """
    从 KO 编号前缀推断通路一级大类 (基于 KO 公开编号体系，不依赖 KEGG 付费库)。

    KO 编号前缀与大类对应关系:
      K00000-K05xxx → metabolism
      K06xxx-K12xxx → genetic information processing
      K13xxx-K17xxx → environmental information processing
      K18xxx-K20xxx → cellular processes
      K21xxx-K23xxx → organismal systems
      K24xxx-K25xxx → human disease
    """
    vec = np.zeros(6, dtype=np.float32)
    if pd.isna(ko_field) or ko_field in ("-", "", "NA"):
        return vec

    s = str(ko_field)
    if any(x in s for x in ["K0", "K1", "K00", "K01", "K02", "K03", "K04", "K05"]):
        vec[0] = 1.0  # metabolism
    if any(x in s for x in ["K06", "K07", "K08", "K09", "K10", "K11", "K12"]):
        vec[1] = 1.0  # genetic info processing
    if any(x in s for x in ["K13", "K14", "K15", "K16", "K17"]):
        vec[2] = 1.0  # environmental info processing
    if any(x in s for x in ["K18", "K19", "K20"]):
        vec[3] = 1.0  # cellular processes
    if any(x in s for x in ["K21", "K22", "K23"]):
        vec[4] = 1.0  # organismal systems
    if any(x in s for x in ["K24", "K25"]):
        vec[5] = 1.0  # human disease
    # 如果上述都不匹配, 默认归入 metabolism
    if vec.sum() == 0:
        vec[0] = 0.5
    return vec


def build_functional_features(
    eggnog_path: Optional[str] = None,
    gene_list: Optional[list] = None,
    extra_dim: int = 0,
) -> pd.DataFrame:
    """
    构建基因功能特征矩阵。

    流程:
      1. 读取 eggNOG 注释, 提取 COG + GO 特征
      2. 从 eggNOG 的 KEGG_ko 列提取 KO 编号, 推断通路层级特征
      3. 合并为统一特征向量 (25+3+6 = 34维, 或可按需裁剪)
      4. 填充缺失基因（无注释 → 全零向量）
      5. 对 gene_list 对齐输出

    参数:
        eggnog_path: eggNOG 注释文件 (gene → COG_category, GO_terms, KEGG_ko)
        gene_list:   要包含的基因列表 (如物种表的所有列名)
        extra_dim:   额外可扩展维度

    返回:
        features: (n_genes, n_dims) DataFrame, 索引为 gene ID
    """
    feature_parts = {}
    feature_dims = 0

    # ── 1. COG 特征 (25维) ──
    cog_features = None
    if eggnog_path and Path(eggnog_path).exists():
        egg = pd.read_csv(eggnog_path, sep="\t", index_col=0)
        # 尝试不同列名
        cog_col = None
        for candidate in ["COG_category", "COG_cat", "cog", "COG"]:
            if candidate in egg.columns:
                cog_col = candidate
                break

        if cog_col:
            egg_unique = egg[~egg.index.duplicated(keep="first")]
            cog_features = {}
            for gene_id in egg_unique.index:
                vec = _parse_eggnog_cog(egg_unique.loc[gene_id, cog_col])
                if vec.sum() > 0:
                    cog_features[gene_id] = vec
            n_cog_dim = len(COG_CATEGORIES)
            feature_dims += n_cog_dim
            print(f"[功能特征] COG: {cog_col} → {n_cog_dim}维, {len(cog_features)} 个基因有注释")
        else:
            print(f"[功能特征] COG: 未找到 COG_category 列 (可选列: {list(egg.columns[:10])})")
    else:
        print("[功能特征] eggNOG 文件未提供或不存在")

    # ── 2. GO 特征 (3维) ──
    go_features = None
    if eggnog_path and Path(eggnog_path).exists():
        egg = pd.read_csv(eggnog_path, sep="\t", index_col=0)
        go_col = None
        for candidate in ["GOs", "GO_terms", "GO", "Gene_Ontology"]:
            if candidate in egg.columns:
                go_col = candidate
                break
        if go_col:
            egg_unique = egg[~egg.index.duplicated(keep="first")]
            go_features = {}
            for gene_id in egg_unique.index:
                vec = _parse_eggnog_go(egg_unique.loc[gene_id, go_col])
                go_features[gene_id] = vec
            feature_dims += 3
            print(f"[功能特征] GO: {go_col} → 3维")
        else:
            # 没有 GO 列也继续, 只是少了 3 维
            pass

    # ── 3. KO 通路层级特征 (6维, 从 eggNOG KEGG_ko 列提取) ──
    ko_features = None
    if eggnog_path and Path(eggnog_path).exists():
        egg = pd.read_csv(eggnog_path, sep="\t", index_col=0)
        ko_col = None
        for candidate in ["KEGG_ko", "KO", "kegg_ko", "ko", "KEGG_Orthology"]:
            if candidate in egg.columns:
                ko_col = candidate
                break
        if ko_col:
            egg_unique = egg[~egg.index.duplicated(keep="first")]
            ko_features = {}
            for gene_id in egg_unique.index:
                vec = _parse_ko_hierarchy(egg_unique.loc[gene_id, ko_col])
                ko_features[gene_id] = vec
            feature_dims += 6
            print(f"[功能特征] KO (eggNOG KEGG_ko): {ko_col} → 6维")
        else:
            print("[功能特征] KO: eggNOG 中未找到 KEGG_ko 列 (可选, 不影响流程)")
    else:
        print("[功能特征] KO: eggNOG 文件未提供")

    # ── 4. 合并 ──
    if gene_list is None:
        if eggnog_path and Path(eggnog_path).exists():
            gene_list = list(pd.read_csv(eggnog_path, sep="\t", index_col=0, skiprows=4).index)
        else:
            raise ValueError("请提供 gene_list 或 eggnog_path")

    feature_dims += extra_dim
    # 至少保证有 1 维 (避免空特征矩阵)
    if feature_dims == 0:
        feature_dims = 1
    n_genes = len(gene_list)
    feature_matrix = np.zeros((n_genes, feature_dims), dtype=np.float32)

    gene_to_idx = {g: i for i, g in enumerate(gene_list)}
    offset = 0

    # 填充 COG
    if cog_features:
        n_cog = len(COG_CATEGORIES)
        for gene_id, vec in cog_features.items():
            if gene_id in gene_to_idx:
                idx = gene_to_idx[gene_id]
                feature_matrix[idx, offset:offset + n_cog] = vec
        offset += n_cog

    # 填充 GO
    if go_features:
        for gene_id, vec in go_features.items():
            if gene_id in gene_to_idx:
                idx = gene_to_idx[gene_id]
                feature_matrix[idx, offset:offset + 3] = vec
        offset += 3

    # 填充 KO 通路层级
    if ko_features:
        for gene_id, vec in ko_features.items():
            if gene_id in gene_to_idx:
                idx = gene_to_idx[gene_id]
                feature_matrix[idx, offset:offset + 6] = vec
        offset += 6

    # 构造列名
    columns = [f"COG_{c}" for c in COG_CATEGORIES] if cog_features else []
    if go_features:
        columns += ["GO_BP", "GO_MF", "GO_CC"]
    if ko_features:
        columns += ["KO_metab", "KO_genet", "KO_env", "KO_cell", "KO_org", "KO_dis"]

    for d in range(extra_dim):
        columns.append(f"EXTRA_{d:02d}")

    df = pd.DataFrame(feature_matrix, index=gene_list, columns=columns)

    # 统计
    nonzero_genes = (df.values.sum(axis=1) > 0).sum()
    print(f"[功能特征] 汇总: {n_genes} 基因 × {feature_dims} 维, "
          f"{nonzero_genes}/{n_genes} ({nonzero_genes/n_genes*100:.1f}%) 有功能注释")
    print(df.head(5).round(1))

    return df
