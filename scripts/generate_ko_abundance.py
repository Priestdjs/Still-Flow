#!/usr/bin/env python3
"""
从 eggNOG 注释文件提取 KO (KEGG Orthology)，生成 KO 丰度矩阵。

eggNOG-mapper 输出中 KEGG_ko 列包含 KO 编号，无需额外对接 KEGG 付费数据库。
将基因水平的 TPM 值按 KO 编号汇总。

用法:
    python generate_ko_abundance.py <tpm_matrix> <eggnog_annotations> <output_tsv>

示例:
    python generate_ko_abundance.py gene_tpm_filtered.tsv pangenome_annotations.tsv ko_abundance.tsv
"""

import sys
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.utils import safe_main, check_file_exists


def generate_ko_matrix(tpm_file, eggnog_file, output_file):
    """
    从 eggNOG 注释生成 KO 丰度矩阵。

    参数:
        tpm_file:    过滤后的 TPM 矩阵文件路径
        eggnog_file: eggNOG 注释文件路径 (含 KEGG_ko 列)
        output_file: KO 丰度矩阵输出路径
    """
    # 读取 TPM 矩阵
    tpm_df = pd.read_csv(tpm_file, sep='\t', index_col=0)
    if tpm_df.empty:
        print("错误: TPM 矩阵为空", file=sys.stderr)
        sys.exit(1)

    # 解析 eggNOG 注释，提取 KO 列
    # 注意: eggNOG 输出中同一基因可能有多行 (匹配到多个 ortholog)，
    # 因此不能使用 index_col=0，需按基因名去重
    egg = pd.read_csv(eggnog_file, sep='\t')

    # 基因名列名可能以 # 开头 (如 #query)
    gene_col = egg.columns[0]

    # 尝试匹配 KO 列名 (eggNOG v5+ 使用 KEGG_ko)
    ko_col = None
    for candidate in ["KEGG_ko", "KO", "kegg_ko", "ko", "KEGG_Orthology"]:
        if candidate in egg.columns:
            ko_col = candidate
            break

    if ko_col is None:
        print("警告: eggNOG 注释中未找到 KO 列，将输出空矩阵", file=sys.stderr)
        print(f"  可用列: {list(egg.columns[:15])}", file=sys.stderr)
        pd.DataFrame().to_csv(output_file, sep='\t')
        return

    # 构建 gene → KO 映射
    # 筛选有有效 KO 的行，去重取每个基因的第一个 KO
    ko_df = egg[[gene_col, ko_col]].copy()
    ko_df[ko_col] = ko_df[ko_col].fillna('').astype(str)
    mask = ~ko_df[ko_col].isin(['', '-', 'NA', 'nan'])
    ko_df = ko_df[mask].drop_duplicates(subset=[gene_col])

    gene_ko = {}
    for _, row in ko_df.iterrows():
        gene_id = row[gene_col]
        ko_raw = row[ko_col]
        # 取第一个 KO
        ko_str = ko_raw.split(",")[0].strip()
        # 处理 "ko:K00001" 格式 → "K00001"
        if ':' in ko_str:
            ko_str = ko_str.split(':')[-1].strip()
        gene_ko[gene_id] = ko_str

    if not gene_ko:
        print("警告: 未找到有效的 KO 注释", file=sys.stderr)
        pd.DataFrame().to_csv(output_file, sep='\t')
        return

    # 映射基因到 KO
    gene_to_ko = pd.Series(gene_ko)
    common_genes = tpm_df.index.intersection(gene_to_ko.index)

    if len(common_genes) == 0:
        print("警告: TPM 矩阵中的基因与 eggNOG KO 注释无交集", file=sys.stderr)
        pd.DataFrame().to_csv(output_file, sep='\t')
        return

    tpm_filtered = tpm_df.loc[common_genes]
    ko_mapping = gene_to_ko.loc[common_genes]

    # 按 KO 汇总 TPM
    ko_abundance = {}
    for sample in tpm_filtered.columns:
        ko_tpm = tpm_filtered[sample].groupby(ko_mapping).sum()
        ko_abundance[sample] = ko_tpm

    ko_df = pd.DataFrame(ko_abundance)
    ko_df.index.name = 'ko_id'
    ko_df.to_csv(output_file, sep='\t')

    print(f"生成 KO 丰度矩阵: {output_file}")
    print(f"  输入基因数: {len(tpm_df)}")
    print(f"  已注释基因数: {len(common_genes)}")
    print(f"  唯一 KO 数: {len(ko_df)}")


def main():
    if len(sys.argv) != 4:
        print(__doc__)
        sys.exit(1)

    tpm_file = sys.argv[1]
    eggnog_file = sys.argv[2]
    output_file = sys.argv[3]

    check_file_exists(tpm_file)
    check_file_exists(eggnog_file)

    generate_ko_matrix(tpm_file, eggnog_file, output_file)


if __name__ == "__main__":
    safe_main(main)()
