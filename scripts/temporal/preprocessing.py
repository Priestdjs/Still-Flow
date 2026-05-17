"""
数据预处理模块 - 加载、过滤、标准化

处理流程:
  1. 读取CSV: 样本×物种的TPM矩阵
  2. 低丰度过滤: 在>50%样本中 TPM < 10 的物种剔除
  3. Robust Z-score 标准化: 对每个物种独立做 (中位数居中, IQR缩放)
     (选择Z-score而非CLR: TPM不是原始组成型计数, CLR的前提假设不成立)
  4. 按时间点聚合生物学重复 (取均值, 用于网络构建和降维)

输入要求:
  - species_table.csv: 行=Sample, 列=Species, 值=TPM
  - metadata.csv: 列必须包含 SampleID, Timepoint

输出:
  - filtered_table: 过滤后的物种表 (样本×物种)
  - normalized_table: Z-score标准化后的表
  - timepoint_agg: 按时间点聚合后的表 (时间点×物种, 取重复均值)
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional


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
