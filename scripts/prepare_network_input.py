#!/usr/bin/env python3
"""
网络输入数据准备 — 土壤宏转录组专用

策略:
  1. 仅保留蛋白编码基因 (CDS) — 剔除 rRNA / 非编码 RNA
  2. 剔除在 >90% 样本中 TPM < 1 的噪音基因
  3. 按 MAD (中位数绝对偏差) 选取高变异基因 — 捕捉处理差异而非持家基因

用法:
  python scripts/prepare_network_input.py \
      --tpm results/genecatalog/gene_tpm_matrix_filtered.tsv \
      --cds_list results/genecatalog/pangenome.aa \
      --metadata data/metadata.csv \
      --output results/network/species_table_filtered.tsv \
      --top_n 2500
"""

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))

import numpy as np
import pandas as pd
from temporal.preprocessing import robust_zscore, aggregate_by_timepoint


def load_cds_genes(pangenome_aa: str) -> set:
    """从 pangenome.aa 提取蛋白编码基因 ID 列表"""
    cds = set()
    with open(pangenome_aa) as f:
        for line in f:
            if line.startswith(">"):
                cds.add(line[1:].split()[0])
    return cds


def mad_filter(tpm: pd.DataFrame, cds_genes: set, top_n: int = 2500,
               max_zero_frac: float = 0.9, min_tpm: float = 1.0) -> pd.DataFrame:
    """
    三步过滤:
      1. 仅保留 CDS
      2. 剔除在 >max_zero_frac 样本中 TPM < min_tpm 的噪音基因
      3. 按 MAD 排序取 top_n 高变异基因
    """
    n_samples = tpm.shape[1]

    # Step 1: CDS only (rows that are in cds_genes)
    cds_mask = tpm.index.isin(cds_genes)
    tpm_cds = tpm.loc[cds_mask]
    print(f"[CDS过滤] {tpm_cds.shape[0]}/{tpm.shape[0]} 个蛋白编码基因")

    # Step 2: 去噪音
    noise_mask = (tpm_cds < min_tpm).sum(axis=1) / n_samples > max_zero_frac
    tpm_clean = tpm_cds.loc[~noise_mask]
    print(f"[去噪] 剔除 {noise_mask.sum()} 个噪音基因 (TPM<{min_tpm} 在 >{max_zero_frac:.0%} 样本中)")
    print(f"[去噪] 保留 {tpm_clean.shape[0]} 个基因")

    # Step 3: MAD 高变异 (中位数绝对偏差)
    median = tpm_clean.median(axis=1)
    mad = tpm_clean.subtract(median, axis=0).abs().median(axis=1)
    top_idx = mad.nlargest(top_n).index
    tpm_top = tpm_clean.loc[top_idx]
    print(f"[MAD] Top {len(tpm_top)} 高变异基因, "
          f"MAD 范围: [{mad[top_idx].min():.1f}, {mad[top_idx].max():.1f}]")

    return tpm_top


def main():
    parser = argparse.ArgumentParser(description="网络输入数据准备 (土壤宏转录组)")
    parser.add_argument("--tpm", required=True, help="TPM矩阵 (func模块产出, gene×sample)")
    parser.add_argument("--cds_list", required=True, help="pangenome.aa 路径 (蛋白编码基因列表)")
    parser.add_argument("--metadata", required=True, help="样本元数据CSV")
    parser.add_argument("--output", required=True, help="输出: 过滤后的物种表")
    parser.add_argument("--top_n", type=int, default=2500)
    args = parser.parse_args()

    # 读 TPM
    tpm = pd.read_csv(args.tpm, sep="\t", index_col=0)
    print(f"[加载] TPM: {tpm.shape[0]} genes × {tpm.shape[1]} samples")

    # 加载 CDS 名单
    cds = load_cds_genes(args.cds_list)
    print(f"[CDS] pangenome.aa 中 {len(cds)} 个蛋白编码基因")

    # 三步过滤
    tpm_filtered = mad_filter(tpm, cds, top_n=args.top_n)

    # 转置为 sample × gene
    tpm_t = tpm_filtered.T
    tpm_t.index.name = "SampleID"

    # Robust Z-score
    normalized = robust_zscore(tpm_t)

    # 时间点聚合
    meta = pd.read_csv(args.metadata)
    tp_agg = aggregate_by_timepoint(tpm_t, meta)
    tp_norm = robust_zscore(tp_agg)

    # 输出
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tp_agg.to_csv(out_path, sep="\t")

    norm_path = out_path.parent / "species_table_norm.tsv"
    tp_norm.to_csv(norm_path, sep="\t")

    print(f"\n完成: {tpm_filtered.shape[0]} 基因")
    print(f"  物种表: {out_path} ({tp_agg.shape[0]} 时间点 × {tp_agg.shape[1]} 基因)")
    print(f"  标准化: {norm_path}")


if __name__ == "__main__":
    main()
