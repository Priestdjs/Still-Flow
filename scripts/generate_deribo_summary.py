#!/usr/bin/env python3
"""
生成去 rRNA 处理的综合统计报告。

使用 sortmeRNA (HMM概率模型) 过滤 rRNA reads，
统计过滤前后 reads 数量、去除比例，并解析 sortmeRNA 日志。

用法:
    python generate_deribo_summary.py <samples> <results_dir> <output_tsv>

示例:
    python generate_deribo_summary.py "sample1,sample2,sample3" results summary.tsv
"""

import sys
import gzip
import re
from pathlib import Path

# 确保项目根目录在 PYTHONPATH 中，使 scripts 模块可导入
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.utils import parse_samples, ensure_dir, safe_main


def count_fastq_reads(fastq_file):
    """统计 FASTQ 文件中的 reads 数量 (每 4 行 = 1 条 read)"""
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


def parse_sortmerna_log(log_path):
    """
    从 sortmeRNA 日志提取统计信息。

    sortmeRNA 日志中通常包含:
      - Total reads = N
      - Total reads failing = N (rRNA)
      - Total reads passing = N (non-rRNA)
    """
    stats = {"total": 0, "rRNA": 0, "non_rRNA": 0}
    if not Path(log_path).exists():
        return stats

    with open(log_path, 'r') as f:
        text = f.read()

    m = re.search(r'Total reads[=:\s]+(\d+)', text, re.IGNORECASE)
    if m:
        stats["total"] = int(m.group(1))
    m = re.search(r'Total reads failing[=:\s]+(\d+)', text, re.IGNORECASE)
    if m:
        stats["rRNA"] = int(m.group(1))
    m = re.search(r'Total reads passing[=:\s]+(\d+)', text, re.IGNORECASE)
    if m:
        stats["non_rRNA"] = int(m.group(1))

    # 备选: sortmeRNA 4.x 使用 "pass" 计数
    if stats["total"] == 0:
        m = re.search(r'(\d+)\s+reads\s+processed', text, re.IGNORECASE)
        if m:
            stats["total"] = int(m.group(1))

    # 从paired fragments估算 (sortmeRNA以fragment为单位)
    if stats["total"] == 0:
        m = re.search(r'Results:\s+(\d+)\s+of\s+(\d+)\s+reads\s+passing',
                      text, re.IGNORECASE)
        if m:
            stats["non_rRNA"] = int(m.group(1))
            stats["total"] = int(m.group(2))
            stats["rRNA"] = stats["total"] - stats["non_rRNA"]

    return stats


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
        "rRNA_removed_reads",
        "rRNA_removed_percent"
    ]
    with open(output_tsv, 'w') as f:
        f.write("\t".join(header) + "\n")

    for sample in samples:
        # 统计修剪后 (输入) 的 reads 数
        r1_trimmed = results_path / "trimmed" / f"{sample}_1_trimmed.fq.gz"
        total_reads = count_fastq_reads(str(r1_trimmed))

        # 统计去 rRNA 后的 reads 数
        r1_clean = results_path / "rrna_removed" / f"{sample}_1_clean.fq.gz"
        clean_reads = count_fastq_reads(str(r1_clean))

        removed_reads = total_reads - clean_reads

        # 解析 sortmeRNA 日志获取更详细的统计
        log_path = results_path.parent / "logs" / "sortmerna" / f"{sample}.log"
        smr_stats = parse_sortmerna_log(str(log_path))

        if total_reads > 0:
            removed_pct = (removed_reads / total_reads) * 100
        else:
            removed_pct = 0.0

        row = [
            sample, str(total_reads), str(clean_reads),
            str(removed_reads), f"{removed_pct:.2f}"
        ]
        with open(output_tsv, 'a') as f:
            f.write("\t".join(row) + "\n")

        extra = ""
        if smr_stats["total"] > 0:
            extra = (f", sortmeRNA: {smr_stats['total']} total, "
                     f"{smr_stats['rRNA']} rRNA, {smr_stats['non_rRNA']} pass")
        print(f"  {sample}: 输入={total_reads}, 保留={clean_reads}, "
              f"去除={removed_reads} ({removed_pct:.2f}%){extra}")

    print(f"\n统计报告: {output_tsv}")
    print(f"共处理 {len(samples)} 个样本")


if __name__ == "__main__":
    safe_main(main)()
