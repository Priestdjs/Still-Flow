#!/usr/bin/env python3
"""
根据 TPM 和计数阈值过滤低丰度基因。

过滤规则: 基因在任一条件满足即被保留:
  - 在所有样本中的平均 TPM >= min_tpm
  - 在所有样本中的最大 counts >= min_counts

用法:
    python filter_low_abundance.py <count_tsv> <tpm_tsv> <min_tpm> <min_counts> <output_count> <output_tpm>

示例:
    python filter_low_abundance.py gene_count.tsv gene_tpm.tsv 1.0 10 filtered_count.tsv filtered_tpm.tsv
"""

import sys
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.utils import safe_main, check_file_exists


def filter_genes(count_file, tpm_file, min_tpm, min_counts, output_count, output_tpm):
    """
    根据 TPM 和计数阈值过滤低丰度基因。

    参数:
        count_file: 输入计数矩阵路径
        tpm_file: 输入 TPM 矩阵路径
        min_tpm: 最小平均 TPM 阈值
        min_counts: 最小最大计数阈值
        output_count: 过滤后的计数矩阵输出路径
        output_tpm: 过滤后的 TPM 矩阵输出路径
    """
    # 读取矩阵
    count_df = pd.read_csv(count_file, sep='\t', index_col=0)
    tpm_df = pd.read_csv(tpm_file, sep='\t', index_col=0)

    if count_df.empty or tpm_df.empty:
        print("错误: 输入矩阵为空", file=sys.stderr)
        sys.exit(1)

    # 计算统计指标
    mean_tpm = tpm_df.mean(axis=1)      # 每个基因的平均 TPM
    max_counts = count_df.max(axis=1)   # 每个基因的最大计数

    # 过滤: 平均 TPM >= 阈值 且 最大计数 >= 阈值
    keep = (mean_tpm >= min_tpm) & (max_counts >= min_counts)
    filtered_count = count_df[keep]
    filtered_tpm = tpm_df[keep]

    # 保存
    filtered_count.to_csv(output_count, sep='\t')
    filtered_tpm.to_csv(output_tpm, sep='\t')

    print(f"低丰度过滤结果:")
    print(f"  输入基因数: {len(count_df)}")
    print(f"  保留基因数: {len(filtered_count)}")
    print(f"  去除基因数: {len(count_df) - len(filtered_count)}")
    print(f"  保留比例: {len(filtered_count)/len(count_df)*100:.1f}%")
    print(f"  过滤阈值: min_TPM={min_tpm}, min_counts={min_counts}")
    print(f"  输出文件: {output_count}, {output_tpm}")


def main():
    if len(sys.argv) != 7:
        print(__doc__)
        sys.exit(1)

    count_file = sys.argv[1]
    tpm_file = sys.argv[2]
    min_tpm = float(sys.argv[3])
    min_counts = int(sys.argv[4])
    output_count = sys.argv[5]
    output_tpm = sys.argv[6]

    check_file_exists(count_file)
    check_file_exists(tpm_file)

    filter_genes(count_file, tpm_file, min_tpm, min_counts, output_count, output_tpm)


if __name__ == "__main__":
    safe_main(main)()
