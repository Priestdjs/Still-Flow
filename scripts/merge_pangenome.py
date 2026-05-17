#!/usr/bin/env python3
"""
合并所有样本的非冗余基因集，构建泛基因组 (Pangenome)。

功能:
  1. 收集每个样本的 CD-HIT 去冗余结果
  2. 在基因 ID 前添加样本名前缀，避免冲突
  3. 合并为单一的 AA 和 NT 序列文件
  4. 提示下一步操作（运行 CD-HIT 全局去冗余）

用法:
    python merge_pangenome.py <samples> <results_dir> <output_aa> <output_nt>

示例:
    python merge_pangenome.py "sample1,sample2,sample3" results pangenome.aa pangenome.ffn
"""

import sys
from pathlib import Path

import os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.utils import parse_samples, ensure_dir, safe_main


def merge_pangenome(samples, results_dir, output_aa, output_nt):
    """
    合并样本的非冗余基因集。

    参数:
        samples: 样本名称列表
        results_dir: 结果目录路径
        output_aa: 输出的氨基酸序列文件路径
        output_nt: 输出的核苷酸序列文件路径
    """
    results_path = Path(results_dir)
    ensure_dir(Path(output_aa).parent)

    nr_count = 0
    aa_count = 0
    nt_count = 0

    # 合并氨基酸序列
    with open(output_aa, 'w') as out_aa:
        for sample in samples:
            nr_file = results_path / "nr_genecatalog" / f"{sample}.nr.aa"
            if nr_file.exists():
                with open(nr_file, 'r') as f:
                    for line in f:
                        if line.startswith(">"):
                            line = f">{sample}|{line[1:]}"
                            aa_count += 1
                        out_aa.write(line)
                nr_count += 1
            else:
                print(f"警告: 样本 {sample} 的 NR 文件不存在: {nr_file}",
                      file=sys.stderr)

    # 合并核苷酸序列（优先使用 nr.ffn，回退到 genes.ffn）
    with open(output_nt, 'w') as out_nt:
        for sample in samples:
            nr_file = results_path / "nr_genecatalog" / f"{sample}.nr.ffn"
            genes_file = results_path / "gene_prediction" / f"{sample}.genes.ffn"
            ffn_file = nr_file if nr_file.exists() else (genes_file if genes_file.exists() else None)
            if ffn_file:
                with open(ffn_file, 'r') as f:
                    for line in f:
                        if line.startswith(">"):
                            line = f">{sample}|{line[1:]}"
                            nt_count += 1
                        out_nt.write(line)
            else:
                print(f"警告: 样本 {sample} 的核苷酸文件不存在", file=sys.stderr)

    if aa_count == 0:
        print("警告: 未找到任何基因序列，将生成空泛基因组", file=sys.stderr)
        Path(output_aa).touch()
        Path(output_nt).touch()
        return

    print(f"合并 {nr_count}/{len(samples)} 个样本的泛基因组:")
    print(f"  氨基酸序列数: {aa_count}")
    print(f"  核苷酸序列数: {nt_count}")
    print(f"  氨基酸文件: {output_aa}")
    print(f"  核苷酸文件: {output_nt}")
    print(f"\n下一步: 使用 CD-HIT 进行全局去冗余:")
    print(f"  cd-hit -i {output_aa} -o pangenome.aa -c 0.95 -T 8 -M 16000")


def main():
    if len(sys.argv) != 5:
        print(__doc__)
        sys.exit(1)

    samples = parse_samples(sys.argv[1])
    if not samples:
        print("错误: 未提供样本名称", file=sys.stderr)
        sys.exit(1)

    results_dir = sys.argv[2]
    output_aa = sys.argv[3]
    output_nt = sys.argv[4]

    merge_pangenome(samples, results_dir, output_aa, output_nt)


if __name__ == "__main__":
    safe_main(main)()
