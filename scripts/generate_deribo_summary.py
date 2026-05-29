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


def parse_ribodetector_log(log_path):
    """从 RiboDetector 日志提取统计信息."""
    stats = {"total_seqs": 0, "non_rRNA": 0, "rRNA": 0}
    if not Path(log_path).exists():
        return stats
    with open(log_path, 'r') as f:
        text = f.read()
    m = re.search(r'Processed\s+(?:\x1b\[[0-9;]*m)*(\d+)(?:\x1b\[[0-9;]*m)*\s+sequences', text)
    if m:
        stats["total_seqs"] = int(m.group(1))
    m = re.search(r'Detected\s+(?:\x1b\[[0-9;]*m)*(\d+)(?:\x1b\[[0-9;]*m)*\s+non-rRNA', text)
    if m:
        stats["non_rRNA"] = int(m.group(1))
    m = re.search(r'Detected\s+(?:\x1b\[[0-9;]*m)*(\d+)(?:\x1b\[[0-9;]*m)*\s+rRNA', text)
    if m:
        stats["rRNA"] = int(m.group(1))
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
    project_root = Path(__file__).resolve().parent.parent
    ensure_dir(Path(output_tsv).parent)

    header = [
        "sample", "total_input_reads", "sortmerna_rRNA_removed",
        "ribodetector_rRNA_removed", "total_rRNA_removed_reads",
        "non_rRNA_reads_final", "rRNA_removed_percent"
    ]
    with open(output_tsv, 'w') as f:
        f.write("\t".join(header) + "\n")

    for sample in samples:
        # 从 sortmerna 日志获取输入 reads 和去除的 rRNA
        smr_log = project_root / "logs" / "sortmerna" / f"{sample}.log"
        total_reads = 0
        smr_rrna = 0
        if smr_log.exists():
            with open(smr_log, 'r') as f:
                text = f.read()
            m = re.search(r'all_reads_count=\s*(\d+)', text)
            if m:
                total_reads = int(m.group(1))
            matches = re.findall(r'total_aligned=\s*(\d+)', text)
            if matches:
                smr_rrna = int(matches[-1])

        # 从 RiboDetector 日志获取额外去除的 rRNA
        rdr_log = project_root / "logs" / "ribodetector" / f"{sample}.log"
        rdr_stats = parse_ribodetector_log(str(rdr_log))

        # 统计最终 clean reads
        r1_clean = results_path / "rrna_removed" / f"{sample}_1_clean.fq.gz"
        clean_reads = count_fastq_reads(str(r1_clean))

        total_rrna = smr_rrna + rdr_stats["rRNA"]
        if total_reads > 0:
            removed_pct = (total_rrna / total_reads) * 100
        else:
            removed_pct = 0.0

        row = [
            sample, str(total_reads), str(smr_rrna),
            str(rdr_stats["rRNA"]), str(total_rrna),
            str(clean_reads), f"{removed_pct:.2f}"
        ]
        with open(output_tsv, 'a') as f:
            f.write("\t".join(row) + "\n")

        print(f"  {sample}: 输入={total_reads}, "
              f"sortmerna去除={smr_rrna}, RiboDetector去除={rdr_stats['rRNA']}, "
              f"总去除={total_rrna} ({removed_pct:.2f}%), 保留={clean_reads}")

    print(f"\n统计报告: {output_tsv}")
    print(f"共处理 {len(samples)} 个样本")


if __name__ == "__main__":
    safe_main(main)()
