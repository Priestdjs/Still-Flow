"""
数据预处理模块 - 加载、过滤、标准化

处理流程 (旧版, 向后兼容):
  1. 读取CSV: 样本×物种的TPM矩阵
  2. 低丰度过滤: 在>50%样本中 TPM < 10 的物种剔除
  3. Robust Z-score 标准化: 对每个物种独立做 (中位数居中, IQR缩放)
  4. 按时间点聚合生物学重复 (取均值, 用于网络构建和降维)

双轨过滤 (新版):
  1. 基础过滤: >=2样本TPM>0 AND mean TPM >= 1
  2. Track A: 全基因 → 方差 top 2500 → all_hvg
  3. Track B: protein-coding (pangenome.aa) → 方差 top 2500 → coding_hvg
     同时保留全部 coding 基因作为富集背景

输入要求:
  - species_table.csv: 行=Sample, 列=Species, 值=TPM
  - metadata.csv: 列必须包含 SampleID, Timepoint
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, List, Set


def load_data(
    species_path: str,
    metadata_path: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """读取物种表和元数据, 做基础校验"""
    # 自动检测分隔符: .tsv/.txt 用 tab, .csv 用逗号
    path_str = str(species_path)
    sep = "\t" if path_str.endswith((".tsv", ".txt")) else ","
    species = pd.read_csv(species_path, index_col=0, sep=sep)
    meta = pd.read_csv(metadata_path)

    # 校验
    common = set(species.index) & set(meta["SampleID"])
    if len(common) == 0:
        raise ValueError("物种表行名与元数据SampleID没有任何交集!")
    if len(common) < len(meta):
        print(f"[警告] 元数据中有 {len(meta) - len(common)} 个样本不在物种表中, 已跳过")

    print(f"[加载] 物种表: {species.shape[0]}样本 × {species.shape[1]}物种")
    print(f"[加载] 元数据: {len(meta)}条, 字段={list(meta.columns)}")
    return species, meta


def filter_low_abundance(
    table: pd.DataFrame,
    min_tpm: float = 10.0,
    max_zero_frac: float = 0.5,
) -> pd.DataFrame:
    """
    过滤低丰度物种。

    - min_tpm: TPM低于此值视为"低表达"
    - max_zero_frac: 低表达样本占比超过此值即剔除该物种

    逻辑: 如果一个物种在超过50%的样本中 TPM < 10, 则认为它信噪比过低, 剔除。
    """
    n_samples = table.shape[0]
    low_mask = table < min_tpm
    low_fraction = low_mask.sum(axis=0) / n_samples
    keep = low_fraction <= max_zero_frac
    removed = (~keep).sum()
    kept = keep.sum()

    print(f"[过滤] 剔除 {removed}/{table.shape[1]} 个低丰度物种 "
          f"(TPM<{min_tpm} 在 >{max_zero_frac:.0%} 样本中)")
    print(f"[过滤] 保留 {kept} 个物种")

    return table.loc[:, keep]


def robust_zscore(table: pd.DataFrame) -> pd.DataFrame:
    """
    Robust Z-score 标准化 (每个物种独立进行)。

    z = (x - median) / (IQR * 0.7413)

    因子 0.7413 使 IQR 标准化到与标准差可比 (对于正态分布)。
    相比普通 Z-score 更不受极端值影响; 相比 CLR 变换不依赖组成型假设。
    """
    median = table.median(axis=0)
    iqr = table.quantile(0.75, axis=0) - table.quantile(0.25, axis=0)
    # 避免除零: IQR为0的物种(恒定表达)置为0
    iqr_safe = iqr.replace(0, 1.0)
    z = (table - median) / (iqr_safe * 0.7413)

    # 裁剪极端值到 [-5, 5] 防止个别离群点主导
    z = z.clip(-5, 5)

    print(f"[标准化] Robust Z-score: 均值={z.mean().mean():.3f}, "
          f"标准差={z.std().mean():.3f}")
    return z


def aggregate_by_timepoint(
    table: pd.DataFrame,
    metadata: pd.DataFrame,
) -> pd.DataFrame:
    """
    按时间点聚合生物学重复 (取均值)。

    输入表索引是 SampleID, 元数据包含 SampleID -> Timepoint 映射。
    返回时间点×物种矩阵 (时间点排序)。
    """
    # 建立映射
    id_to_tp = dict(zip(metadata["SampleID"], metadata["Timepoint"]))
    common_ids = [s for s in table.index if s in id_to_tp]
    table = table.loc[common_ids]

    # 添加临时时间点列用于分组
    table_tmp = table.copy()
    table_tmp["_Timepoint"] = [id_to_tp[s] for s in table_tmp.index]

    grouped = table_tmp.groupby("_Timepoint").mean()

    # 自然排序时间点 (T1, T2, ..., T14)
    def sort_key(tp_str):
        import re
        nums = re.findall(r'\d+', tp_str)
        return int(nums[0]) if nums else 0

    tp_sorted = sorted(grouped.index, key=sort_key)
    grouped = grouped.loc[tp_sorted]

    print(f"[聚合] {table.shape[0]}样本 → {grouped.shape[0]}个时间点 (取重复均值)")
    return grouped


def preprocess(
    species_path: str,
    metadata_path: str,
    min_tpm: float = 10.0,
    max_zero_frac: float = 0.5,
    aggregate: bool = True,
) -> dict:
    """
    完整预处理流水线。

    返回字典:
      raw: 原始物种表
      filtered: 过滤后 (样本×物种)
      normalized: Z-score标准化后 (样本×物种)
      timepoint_agg: 按时间点聚合 (时间点×物种) - 仅当 aggregate=True
      metadata: 元数据
      species_list: 保留的物种列表
    """
    # Step 1: 加载
    raw, meta = load_data(species_path, metadata_path)

    # Step 2: 过滤低丰度
    filtered = filter_low_abundance(raw, min_tpm=min_tpm, max_zero_frac=max_zero_frac)

    # Step 3: 标准化
    normalized = robust_zscore(filtered)

    result = {
        "raw": raw,
        "filtered": filtered,
        "normalized": normalized,
        "metadata": meta,
        "species_list": list(filtered.columns),
    }

    # Step 4: 按时间点聚合
    if aggregate:
        tp_agg = aggregate_by_timepoint(filtered, meta)
        # 对聚合后的表也做标准化 (用于降维和建图)
        tp_norm = robust_zscore(tp_agg)
        result["timepoint_agg"] = tp_agg
        result["timepoint_norm"] = tp_norm

    print(f"\n[预处理完成] 最终: {len(result['species_list'])} 物种, "
          f"{result['filtered'].shape[0]} 样本")
    print(result["filtered"].iloc[:3, :6])

    return result


# ══════════════════════════════════════════════════════════════
# 双轨过滤 - 新版
# ══════════════════════════════════════════════════════════════

def basic_filter(
    table: pd.DataFrame,
    min_tpm: float = 0.0,
    min_samples: int = 2,
    mean_tpm_min: float = 1.0,
) -> pd.DataFrame:
    """
    基础过滤: 保留在 >= min_samples 个样本中 TPM > min_tpm
               且 mean TPM >= mean_tpm_min 的基因。

    参数:
        table: (n_genes, n_samples) TPM 矩阵, 行=基因, 列=样本
        min_tpm: TPM 下限
        min_samples: 最少表达样本数
        mean_tpm_min: 平均 TPM 下限

    返回:
        filtered: (n_genes_kept, n_samples) 过滤后的 TPM 矩阵
    """
    n_before = table.shape[0]

    # 条件1: 在 >= min_samples 个样本中 TPM > min_tpm
    expressed_mask = (table > min_tpm).sum(axis=1) >= min_samples
    # 条件2: mean TPM >= mean_tpm_min
    mean_mask = table.mean(axis=1) >= mean_tpm_min
    keep = expressed_mask & mean_mask

    filtered = table.loc[keep, :]
    n_after = filtered.shape[0]
    removed = n_before - n_after

    print(f"[基础过滤] >= {min_samples}样本 TPM>{min_tpm} AND mean TPM≥{mean_tpm_min}")
    print(f"  剔除 {removed}/{n_before} 基因, 保留 {n_after} 基因")
    return filtered


def load_cds_genes(pangenome_aa: str) -> Set[str]:
    """
    从 pangenome.aa (氨基酸 FASTA) 提取蛋白编码基因 ID 集合。

    逻辑: 在 .aa 文件中有序列头的基因即有翻译产物 → 蛋白编码基因。
    """
    cds = set()
    with open(pangenome_aa) as f:
        for line in f:
            if line.startswith(">"):
                cds.add(line[1:].split()[0])
    print(f"[CDS] pangenome.aa 中 {len(cds)} 个蛋白编码基因")
    return cds


def variance_filter(
    table: pd.DataFrame,
    top_n: int = 2500,
) -> tuple:
    """
    按方差排序取 top_n 高变异基因。

    参数:
        table: (n_genes, n_samples) TPM 矩阵, 行=基因, 列=样本
        top_n: 保留的高变异基因数量

    返回:
        (filtered_table, gene_list)
    """
    n_before = table.shape[0]
    if n_before <= top_n:
        print(f"[方差筛选] 基因数({n_before}) <= top_n({top_n}), 全部保留")
        return table.copy(), list(table.index)

    variances = table.var(axis=1)
    top_genes = variances.nlargest(top_n).index.tolist()
    filtered = table.loc[top_genes]
    print(f"[方差筛选] {n_before} → {top_n} 高变异基因, "
          f"方差范围 [{variances[top_genes].min():.1f}, {variances[top_genes].max():.1f}]")

    return filtered, top_genes


def two_track_filter(
    tpm: pd.DataFrame,
    pangenome_aa: str,
    top_n: int = 2500,
    min_tpm: float = 0.0,
    min_samples: int = 2,
    mean_tpm_min: float = 1.0,
) -> dict:
    """
    双轨基因过滤。

    Track A: 全基因 → 基础过滤 → 方差 top_n → all_hvg
    Track B: 全基因 → 基础过滤 → CDS 子集 → 方差 top_n → coding_hvg
             + 全部 CDS (作为富集分析背景)

    参数:
        tpm: (n_genes, n_samples) TPM 矩阵, 行=基因, 列=样本
        pangenome_aa: pangenome.aa 路径 (蛋白编码基因列表)
        top_n: 高变异基因数量
        min_tpm, min_samples, mean_tpm_min: 基础过滤参数

    返回:
        {
            "genes_all":          [...],   # 基础过滤后的全部基因
            "all_hvg":            [...],   # 全基因 HVG (2500)
            "coding_hvg":         [...],   # CDS HVG (2500)
            "all_coding":         [...],   # 全部 CDS 基因
            "tpm_all_hvg":        DataFrame,
            "tpm_coding_hvg":     DataFrame,
            "tpm_all_coding":     DataFrame,
        }
    """
    # ── Step 1: 基础过滤 ──
    genes_basic = basic_filter(tpm, min_tpm=min_tpm, min_samples=min_samples,
                               mean_tpm_min=mean_tpm_min)

    # ── Step 2: Track A — 全基因 HVG ──
    tpm_all_hvg, all_hvg_genes = variance_filter(genes_basic, top_n=top_n)

    # ── Step 3: CDS 识别 ──
    cds_set = load_cds_genes(pangenome_aa)

    # ── Step 4: Track B — CDS 子集 ──
    # genes_basic 的 index 是基因名 (gene×sample 方向)
    cds_in_basic = [g for g in genes_basic.index if g in cds_set]
    tpm_all_coding = genes_basic.loc[cds_in_basic]
    print(f"[CDS交集] 基础过滤后 {len(cds_in_basic)}/{len(cds_set)} 个 CDS 基因在表达矩阵中")

    # Track B: CDS → 方差 top_n HVG
    tpm_coding_hvg, coding_hvg_genes = variance_filter(tpm_all_coding, top_n=top_n)

    result = {
        "genes_basic": list(genes_basic.index),
        "all_hvg": all_hvg_genes,
        "coding_hvg": coding_hvg_genes,
        "all_coding": cds_in_basic,
        "tpm_all_hvg": tpm_all_hvg,
        "tpm_coding_hvg": tpm_coding_hvg,
        "tpm_all_coding": tpm_all_coding,
    }

    print(f"\n[双轨过滤完成]")
    print(f"  基础过滤后基因: {len(result['genes_basic'])}")
    print(f"  all_hvg:        {len(all_hvg_genes)}")
    print(f"  coding_hvg:     {len(coding_hvg_genes)}")
    print(f"  all_coding:     {len(cds_in_basic)}")

    return result
