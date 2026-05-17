#!/usr/bin/env python3
"""
生成去 rRNA 处理的综合统计报告。

使用 bowtie2 过滤 rRNA reads，统计过滤前后 reads 数量及去除比例。

用法:
    python generate_deribo_summary.py <samples> <results_dir> <output_tsv>

示例:
    python generate_deribo_summary.py "sample1,sample2,sample3" results summary.tsv
"""

import sys
import gzip
from pathlib import Path

from scripts.utils import parse_samples, ensure_dir, safe_main


def count_fastq_reads(fastq_file):
    """
    统计 FASTQ 文件中的 reads 数量 (每 4 行 = 1 条 read)。

    参数:
        fastq_file: FASTQ 文件路径 (支持 .gz 压缩)

    返回:
        int: reads 数量
    """
    if not Path(fastq_file).exists():
        return 0

    try:
        if str(fastq_file).endswith('.gz'):
            with gzip.open(fastq_file, 'rt') as f:
                return sum(1 for _ in f) // 4
        else:
            with open(fastq_file, 'r') as f:
                return sum(1 for _ in f) // 4
    except Exception as e:
        print(f"警告: 无法读取 {fastq_file}: {e}", file=sys.stderr)
        return 0


def main():
    if len(sys.argv) != 4:
        print(__doc__)
        sys.exit(1)

    samples = parse_samples(sys.argv[1])
    if not samples:
        print("错误: 未提供样本名称", file=sys.stderr)
        sys.exit(1)

    results_dir = sys.argv[2]
    output_tsv = sys.argv[3]

    results_path = Path(results_dir)
    ensure_dir(Path(output_tsv).parent)

    # 写入表头
    header = [
        "sample", "total_input_reads",
        "non_rRNA_reads_final",
        "rRNA_removed_percent"
    ]
    with open(output_tsv, 'w') as f:
        f.write("\t".join(header) + "\n")

    # 处理每个样本
    for sample in samples:
        # 统计修剪后 (输入) 的 reads 数
        r1_trimmed = results_path / "trimmed" / f"{sample}_1_trimmed.fq.gz"
        total_reads = count_fastq_reads(str(r1_trimmed))

        # 统计去 rRNA 后的 reads 数
        r1_clean = results_path / "rrna_removed" / f"{sample}_1_clean.fq.gz"
        clean_reads = count_fastq_reads(str(r1_clean))

        # 计算去除比例
        if total_reads > 0:
            removed_pct = ((total_reads - clean_reads) / total_reads) * 100
        else:
            removed_pct = 0.0

        # 写入数据行
        row = [
            sample,
            str(total_reads),
            str(clean_reads),
            f"{removed_pct:.2f}"
        ]
        with open(output_tsv, 'a') as f:
            f.write("\t".join(row) + "\n")

        print(f"  {sample}: 输入={total_reads}, 保留={clean_reads}, "
              f"去除率={removed_pct:.2f}%")

    print(f"\n统计报告: {output_tsv}")
    print(f"共处理 {len(samples)} 个样本")


if __name__ == "__main__":
    safe_main(main)()
