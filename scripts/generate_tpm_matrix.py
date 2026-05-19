#!/usr/bin/env python3
"""
从 Salmon quant.sf 文件生成基因 TPM 矩阵 (TPM Matrix)。

TPM (Transcripts Per Million) 是标准化的基因表达量，适合跨样本比较。
矩阵的行是基因 ID，列是样本名，值为 TPM 值。

用法:
    python generate_tpm_matrix.py <samples> <results_dir> <output_tsv>

示例:
    python generate_tpm_matrix.py "sample1,sample2,sample3" results gene_tpm_matrix.tsv
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.utils import (
    parse_samples,
    parse_salmon_quant_tpms,
    get_output_dir,
    safe_main,
)


def generate_matrix(samples, results_dir, output_tsv):
    """
    从所有样本的 quant.sf 文件生成 TPM 矩阵。

    参数:
        samples: 样本名称列表
        results_dir: 结果目录路径
        output_tsv: 输出 TSV 文件路径
    """
    results_path = Path(results_dir)
    get_output_dir(output_tsv)

    # 收集所有基因 ID 和 TPM
    all_genes = set()
    sample_tpms = {}

    for sample in samples:
        quant_file = results_path / "quantification" / sample / "quant.sf"

        if not quant_file.exists():
            print(f"警告: 跳过不存在的文件: {quant_file}", file=sys.stderr)
            sample_tpms[sample] = {}
            continue

        tpms = parse_salmon_quant_tpms(quant_file)
        sample_tpms[sample] = tpms
        all_genes.update(tpms.keys())

    if not all_genes:
        print("错误: 未找到任何基因定量数据", file=sys.stderr)
        sys.exit(1)

    # 按基因 ID 排序
    all_genes = sorted(all_genes)

    # 写入矩阵
    with open(output_tsv, 'w') as f:
        header = ['gene_id'] + samples
        f.write('\t'.join(header) + '\n')

        for gene_id in all_genes:
            row = [gene_id]
            for sample in samples:
                tpm = sample_tpms[sample].get(gene_id, 0.0)
                row.append(f"{tpm:.2f}")
            f.write('\t'.join(row) + '\n')

    print(f"生成 TPM 矩阵: {output_tsv}")
    print(f"  样本数: {len(samples)}")
    print(f"  基因数: {len(all_genes)}")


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

    generate_matrix(samples, results_dir, output_tsv)


if __name__ == "__main__":
    safe_main(main)()
