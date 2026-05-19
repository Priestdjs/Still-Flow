#!/usr/bin/env python3
"""
宏转录组组装质量统计 — 计算每个样本的contig N50、总长度等指标。

用法:
    python assembly_stats.py <samples> <results_dir> <output_dir>
"""

import sys
from pathlib import Path


def compute_assembly_stats(contig_file):
    """计算单个contig文件的组装统计"""
    if not Path(contig_file).exists():
        return None

    lengths = []
    with open(contig_file, 'r') as f:
        seq = ''
        for line in f:
            if line.startswith('>'):
                if seq:
                    lengths.append(len(seq))
                    seq = ''
            else:
                seq += line.strip()
        if seq:
            lengths.append(len(seq))

    if not lengths:
        return None

    lengths.sort(reverse=True)
    total = sum(lengths)
    n50_sum = 0
    n50 = 0
    for l in lengths:
        n50_sum += l
        if n50_sum >= total / 2:
            n50 = l
            break

    return {
        "n_contigs": len(lengths),
        "total_bp": total,
        "min": min(lengths),
        "max": max(lengths),
        "n50": n50,
        "mean": total // len(lengths),
        "n_gt_1000": sum(1 for l in lengths if l >= 1000),
        "n_gt_5000": sum(1 for l in lengths if l >= 5000),
    }


def main():
    if len(sys.argv) != 4:
        print(__doc__)
        sys.exit(1)

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from scripts.utils import parse_samples, ensure_dir, safe_main

    samples = parse_samples(sys.argv[1])
    results_dir = Path(sys.argv[2])
    output_dir = Path(sys.argv[3])
    ensure_dir(output_dir)

    summary_path = output_dir / "assembly_summary.tsv"
    with open(summary_path, 'w') as out:
        headers = ["sample", "n_contigs", "total_bp", "n50",
                   "mean_len", "min_len", "max_len",
                   "n_gt_1000", "n_gt_5000"]
        out.write("\t".join(headers) + "\n")
        for sample in samples:
            contig_file = results_dir / "assembly" / sample / "contigs.fa"
            stats = compute_assembly_stats(contig_file)
            if stats is None:
                print(f"  警告: {sample} 无contig文件或为空")
                out.write(f"{sample}\t0\t0\t0\t0\t0\t0\t0\t0\n")
                continue
            out.write("\t".join(str(stats[k]) for k in [
                "n_contigs", "total_bp", "n50", "mean", "min", "max",
                "n_gt_1000", "n_gt_5000"
            ]) + "\n")
            print(f"  {sample}: {stats['n_contigs']} contigs, "
                  f"total={stats['total_bp']/1000:.0f}kb, "
                  f"N50={stats['n50']}bp, "
                  f">1kb={stats['n_gt_1000']}, "
                  f">5kb={stats['n_gt_5000']}")

    print(f"\n汇总: {summary_path}")

    # 全局统计
    all_lengths = []
    for sample in samples:
        contig_file = results_dir / "assembly" / sample / "contigs.fa"
        if contig_file.exists():
            with open(contig_file) as f:
                seq = ''
                for line in f:
                    if line.startswith('>'):
                        if seq:
                            all_lengths.append(len(seq))
                            seq = ''
                    else:
                        seq += line.strip()
                if seq:
                    all_lengths.append(len(seq))

    if all_lengths:
        all_lengths.sort(reverse=True)
        total = sum(all_lengths)
        n50_sum = 0
        n50 = 0
        for l in all_lengths:
            n50_sum += l
            if n50_sum >= total / 2:
                n50 = l
                break
        print(f"全局: {len(all_lengths)} contigs, "
              f"total={total/1e6:.1f}MB, N50={n50}bp")


if __name__ == "__main__":
    from scripts.utils import safe_main
    safe_main(main)()
