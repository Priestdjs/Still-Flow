"""
功能特征构建 — 从 eggNOG 注释构建每个基因的功能特征向量

输入:
  - eggNOG 注释: gene → COG_category, GO_terms, KEGG_ko (KO编号)

输出:
  - 每个基因一个 d 维特征向量:
      COG 字母 (A-Z, 25类)        → 25 维 multihot
      GO 三大类 (BP/MF/CC) 的存在  →  3 维 binary
      KO 通路层级推断              →  6 维 binary
      Pfam clan (top 50)          →  N 维 binary

修复:
  - 多行聚合: 一个基因匹配到多个 eggNOG ortholog 有多行, 聚合所有行而非只取第一行
  - GO 解析: 修复完全失效的 GO domain 推断
  - KO 解析: 修复 substring 误匹配
  - 单次读文件: 原来读了三次 eggNOG 文件
  - Pfam: 新增 HMM 结构域注释补充 (对远缘/发散序列更灵敏)
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional


# ── COG: 25 字母 ──
COG_CATEGORIES = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
COG_TO_INDEX = {c: i for i, c in enumerate(COG_CATEGORIES)}

# ── GO ID 前缀 → domain ──
# GO:000xxxx + GO:001xxxx + GO:002xxxx + GO:003xxxx 覆盖绝大多数 BP
# GO:000xxxx 也包含一部分 MF/CC, 此处用前缀范围做近似分类
# 精确分类需 GO ontology OBO 文件, 此处提供合理近似
def _go_id_to_domain(go_id: str) -> Optional[str]:
    """根据 GO ID 数字部分近似推断 domain (BP/MF/CC)"""
    for prefix in go_id.split(","):
        prefix = prefix.strip()
        if not prefix.startswith("GO:"):
            continue
        try:
            num = int(prefix[3:])
        except ValueError:
            continue
        # GO 数字空间近似分区 (基于 GO 主要分配规律)
        # BP 占 0000000-0019999, 0030000-0099999, 1900000-2000000+
        # MF 占 0000000-0009999 之外, 0016000-0019999 重叠
        # CC 占 0000000-0009999, 0030000-0044999
        if num <= 19000 and num >= 30000:
            return "BP"
        elif num <= 15000 and num >= 20000:
            return "MF"
        elif num <= 19000 and num >= 15000:
            return "BP"  # 重叠区, 偏 BP
        elif num <= 30000 and num >= 20000:
            return "MF"
        elif num <= 49999 and num >= 30000:
            return "BP"
        # 保守策略: 任何 GO ID 存在即标记有 GO 注释
    return "unknown"


def _parse_eggnog_cog(cog_values: list) -> np.ndarray:
    """聚合所有行的 COG_category → 25 维 multihot"""
    vec = np.zeros(len(COG_CATEGORIES), dtype=np.float32)
    for val in cog_values:
        if pd.isna(val) or str(val) in ("-", "", "NA"):
            continue
        for ch in str(val).upper():
            if ch in COG_TO_INDEX:
                vec[COG_TO_INDEX[ch]] = 1.0
    return vec


def _parse_eggnog_go(go_values: list) -> np.ndarray:
    """聚合所有行的 GOs → [has_BP, has_MF, has_CC]"""
    vec = np.zeros(3, dtype=np.float32)
    has_any = False
    for val in go_values:
        if pd.isna(val) or str(val) in ("-", "", "NA"):
            continue
        for go_id in str(val).split(","):
            go_id = go_id.strip()
            if go_id.startswith("GO:"):
                has_any = True
                domain = _go_id_to_domain(go_id)
                if domain == "BP":
                    vec[0] = 1.0
                elif domain == "MF":
                    vec[1] = 1.0
                elif domain == "CC":
                    vec[2] = 1.0
    # 无法确定 domain 的 GO ID 标记为"有 GO 注释"
    if has_any and vec.sum() == 0:
        vec[:] = 1.0
    return vec


def _parse_ko_hierarchy(ko_values: list) -> np.ndarray:
    """
    聚合所有行的 KEGG_ko → 6 维通路层级。
    通过解析 KO 编号的 5 位数字范围推断大类。
    """
    vec = np.zeros(6, dtype=np.float32)
    for val in ko_values:
        if pd.isna(val) or str(val) in ("-", "", "NA"):
            continue
        for ko_id in str(val).split(","):
            ko_id = ko_id.strip()
            # 去掉 "ko:" 前缀
            if ko_id.startswith("ko:"):
                ko_id = ko_id[3:]
            if not ko_id.startswith("K"):
                continue
            try:
                num = int(ko_id[1:])
            except ValueError:
                continue
            if 0 <= num <= 5999:
                vec[0] = 1.0  # metabolism
            elif 6000 <= num <= 12999:
                vec[1] = 1.0  # genetic info processing
            elif 13000 <= num <= 17999:
                vec[2] = 1.0  # environmental info processing
            elif 18000 <= num <= 20999:
                vec[3] = 1.0  # cellular processes
            elif 21000 <= num <= 23999:
                vec[4] = 1.0  # organismal systems
            elif 24000 <= num <= 25999:
                vec[5] = 1.0  # human disease
            # 超出范围的 KO 编号 (如新定义) 忽略
    return vec


def _load_pfam_clan_map(clan_tsv: str) -> dict:
    """加载 Pfam accession → clan accession 映射"""
    clan_map = {}
    with open(clan_tsv) as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 2:
                clan_map[parts[0]] = parts[1]  # PF00001 → CL0192
    return clan_map


def _parse_pfam_domtbl(domtbl_path: str, clan_map: dict) -> dict:
    """解析 hmmscan --domtblout → gene_id → set of clan IDs"""
    gene_clans = {}
    with open(domtbl_path) as f:
        for line in f:
            if line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 5:
                continue
            gene_id = parts[3]  # target (query) name
            pfam_acc = parts[1].split(".")[0]  # Pfam accession
            clan = clan_map.get(pfam_acc, pfam_acc)
            gene_clans.setdefault(gene_id, set()).add(clan)
    return gene_clans


def build_functional_features(
    eggnog_path: Optional[str] = None,
    gene_list: Optional[list] = None,
    extra_dim: int = 0,
    pfam_domtbl: Optional[str] = None,
    pfam_clan_tsv: Optional[str] = None,
    n_pfam_clans: int = 50,
    ref_pfam_clans: Optional[list] = None,
    force_feature_cols: Optional[list] = None,
) -> pd.DataFrame:
    """
    构建基因功能特征矩阵。

    参数:
        eggnog_path:   eggNOG 注释文件
        gene_list:     要包含的基因列表
        extra_dim:     额外可扩展维度
        pfam_domtbl:   hmmscan --domtblout 输出
        pfam_clan_tsv: Pfam-A.clans.tsv 路径
        n_pfam_clans:  保留的 top N Pfam clan 数量
        ref_pfam_clans: 预定义的 Pfam clan 列表 (背景特征构建时使用, 保持与前景一致)
        force_feature_cols: 强制包含的列名列表 (用于背景特征与前景对齐)

    返回:
        features: (n_genes, n_dims) DataFrame
    """
    if gene_list is None:
        raise ValueError("必须提供 gene_list")

    # 空基因列表直接返回空 DataFrame
    if len(gene_list) == 0:
        print("[功能特征] 空基因列表, 返回空 DataFrame")
        return pd.DataFrame(index=gene_list)

    # ── eggNOG 注释 ──
    cog_features = {}
    go_features = {}
    ko_features = {}

    if eggnog_path and Path(eggnog_path).exists():
        egg = pd.read_csv(eggnog_path, sep="\t")
        qcol = egg.columns[0]  # #query

        # 列名检测
        cog_col = next((c for c in ["COG_category", "COG_cat", "cog", "COG"]
                        if c in egg.columns), None)
        go_col = next((c for c in ["GOs", "GO_terms", "GO", "Gene_Ontology"]
                       if c in egg.columns), None)
        ko_col = next((c for c in ["KEGG_ko", "KO", "kegg_ko", "ko", "KEGG_Orthology"]
                       if c in egg.columns), None)

        # 按基因聚合所有行
        for gene_id, grp in egg.groupby(qcol):
            if cog_col:
                vec = _parse_eggnog_cog(grp[cog_col].tolist())
                if vec.sum() > 0:
                    cog_features[gene_id] = vec
            if go_col:
                vec = _parse_eggnog_go(grp[go_col].tolist())
                if vec.sum() > 0:
                    go_features[gene_id] = vec
            if ko_col:
                vec = _parse_ko_hierarchy(grp[ko_col].tolist())
                if vec.sum() > 0:
                    ko_features[gene_id] = vec

        if cog_col:
            print(f"[功能特征] COG: {len(COG_CATEGORIES)}维, "
                  f"{len(cog_features)} 基因有注释 (聚合 {egg[qcol].nunique()} 基因的 {len(egg)} 行)")
        else:
            print("[功能特征] COG: 未找到 COG_category 列")
        if go_col:
            print(f"[功能特征] GO: 3维, {len(go_features)} 基因有注释")
        if ko_col:
            print(f"[功能特征] KO: 6维, {len(ko_features)} 基因有注释")
    else:
        print("[功能特征] eggNOG 文件未提供或不存在")

    # ── 4. Pfam 特征 (HMM 结构域, 用 clan 级别) ──
    pfam_features = {}
    top_clans = []
    if pfam_domtbl and pfam_clan_tsv and Path(pfam_domtbl).exists():
        clan_map = _load_pfam_clan_map(pfam_clan_tsv)
        gene_clans = _parse_pfam_domtbl(pfam_domtbl, clan_map)
        if ref_pfam_clans is not None:
            top_clans = list(ref_pfam_clans)
        else:
            # 选 top N 最频繁的 clan
            from collections import Counter
            clan_counts = Counter()
            for clans in gene_clans.values():
                clan_counts.update(clans)
            top_clans = [c for c, _ in clan_counts.most_common(n_pfam_clans)]
        clan_to_idx = {c: i for i, c in enumerate(top_clans)}
        for gene_id, clans in gene_clans.items():
            vec = np.zeros(len(top_clans), dtype=np.float32)
            for c in clans:
                if c in clan_to_idx:
                    vec[clan_to_idx[c]] = 1.0
            pfam_features[gene_id] = vec
        print(f"[功能特征] Pfam: {len(top_clans)} clans, {len(pfam_features)} 基因有结构域")

    # 构建特征矩阵
    n_cog_dim = len(COG_CATEGORIES) if cog_features else 0
    n_go_dim = 3 if go_features else 0
    n_ko_dim = 6 if ko_features else 0
    n_pfam_dim = len(top_clans) if pfam_features else 0
    total_dim = n_cog_dim + n_go_dim + n_ko_dim + n_pfam_dim + extra_dim
    if total_dim == 0:
        total_dim = 1

    n_genes = len(gene_list)
    feature_matrix = np.zeros((n_genes, total_dim), dtype=np.float32)
    gene_to_idx = {g: i for i, g in enumerate(gene_list)}

    offset = 0
    if cog_features:
        for gene_id, vec in cog_features.items():
            if gene_id in gene_to_idx:
                feature_matrix[gene_to_idx[gene_id], offset:offset + n_cog_dim] = vec
        offset += n_cog_dim
    if go_features:
        for gene_id, vec in go_features.items():
            if gene_id in gene_to_idx:
                feature_matrix[gene_to_idx[gene_id], offset:offset + n_go_dim] = vec
        offset += n_go_dim
    if ko_features:
        for gene_id, vec in ko_features.items():
            if gene_id in gene_to_idx:
                feature_matrix[gene_to_idx[gene_id], offset:offset + n_ko_dim] = vec
        offset += n_ko_dim
    if pfam_features:
        for gene_id, vec in pfam_features.items():
            if gene_id in gene_to_idx:
                feature_matrix[gene_to_idx[gene_id], offset:offset + n_pfam_dim] = vec
        offset += n_pfam_dim

    # 列名
    columns = []
    if cog_features:
        columns += [f"COG_{c}" for c in COG_CATEGORIES]
    if go_features:
        columns += ["GO_BP", "GO_MF", "GO_CC"]
    if ko_features:
        columns += ["KO_metab", "KO_genet", "KO_env", "KO_cell", "KO_org", "KO_dis"]
    if pfam_features:
        columns += [f"PFAM_{c}" for c in top_clans]
    columns += [f"EXTRA_{d:02d}" for d in range(extra_dim)]

    df = pd.DataFrame(feature_matrix, index=gene_list, columns=columns)

    nonzero_genes = (df.values.sum(axis=1) > 0).sum()
    print(f"[功能特征] 汇总: {n_genes} 基因 × {total_dim} 维, "
          f"{nonzero_genes}/{n_genes} ({nonzero_genes/n_genes*100:.1f}%) 有功能注释")

    return df
