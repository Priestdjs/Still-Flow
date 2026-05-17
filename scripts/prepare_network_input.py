#!/usr/bin/env python3
"""
Net模块 Rule 1 - 网络输入数据准备

读取上游 func 模块产出的 TPM 矩阵，做低丰度过滤和标准化，
输出清洁后的物种表供后续网络构建使用。

用法:
  python scripts/prepare_network_input.py \
      --tpm results/genecatalog/gene_tpm_matrix_filtered.tsv \
      --metadata data/metadata.csv \
      --output results/network/species_table_filtered.tsv \
      --min_tpm 10 --max_zero_frac 0.5
"""

import sys
import argparse
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))

import pandas as pd
from temporal.preprocessing import preprocess


def main():
    parser = argparse.ArgumentParser(description="Net模块: 网络输入数据准备")
    parser.add_argument("--tpm", required=True, help="TPM矩阵 (上游func模块产出, gene×sample)")
    parser.add_argument("--metadata", required=True, help="样本元数据CSV")
    parser.add_argument("--output", required=True, help="输出: 过滤标准化后的物种表")
    parser.add_argument("--min_tpm", type=float, default=10.0)
    parser.add_argument("--max_zero_frac", type=float, default=0.5)
    args = parser.parse_args()

    # 上游func模块产出的是 gene×sample 矩阵, 转置为 sample×gene
    import tempfile, os
    tpm_df = pd.read_csv(args.tpm, sep="\t", index_col=0)
    tpm_transposed = tpm_df.T
    tpm_transposed.index.name = "SampleID"
    tmp_dir = Path(args.output).parent
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_tpm_path = str(tmp_dir / ".tpm_transposed.tsv")
    tpm_transposed.to_csv(tmp_tpm_path, sep="\t")

    result = preprocess(
        species_path=tmp_tpm_path,
        metadata_path=args.metadata,
        min_tpm=args.min_tpm,
        max_zero_frac=args.max_zero_frac,
        aggregate=True,
    )
    # 清理临时文件
    try:
        os.remove(tmp_tpm_path)
    except OSError:
        pass

    # 保存过滤后的聚合表 (时间点×物种), 使用TSV格式与上游保持一致
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result["timepoint_agg"].to_csv(out_path, sep="\t")

    # 同时保存标准化版本
    norm_path = out_path.parent / "species_table_norm.tsv"
    result["timepoint_norm"].to_csv(norm_path, sep="\t")

    n_removed = result["raw"].shape[1] - len(result["species_list"])
    print(f"完成: {len(result['species_list'])} 物种保留 ({n_removed} 已过滤)")
    print(f"输出: {out_path} ({result['timepoint_agg'].shape[0]}时间点 × {result['timepoint_agg'].shape[1]}物种)")


if __name__ == "__main__":
    main()
