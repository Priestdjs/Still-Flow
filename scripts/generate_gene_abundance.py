#!/usr/bin/env python3
"""
从基因 TPM 矩阵和 eggNOG 注释文件生成 COG 和 GO 功能丰度矩阵。

COG (Clusters of Orthologous Groups) 和 GO (Gene Ontology) 是两种
常用的基因功能分类体系。本脚本将基因水平的 TPM 值按功能类别汇总。

用法:
    python generate_gene_abundance.py <tpm_matrix> <eggnog_annotations> <output_cog> <output_go>

示例:
    python generate_gene_abundance.py gene_tpm_filtered.tsv eggnog.tsv cog_abundance.tsv go_abundance.tsv
"""

import sys
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.utils import safe_main, check_file_exists


def generate_cog_go_matrices(tpm_file, eggnog_file, output_cog, output_go):
    """
    生成 COG 和 GO 丰度矩阵。

    参数:
        tpm_file: 过滤后的 TPM 矩阵文件路径
        eggnog_file: eggNOG 注释文件路径
        output_cog: COG 丰度矩阵输出路径
        output_go: GO 丰度矩阵输出路径
    """
    # 读取 TPM 矩阵
    tpm_df = pd.read_csv(tpm_file, sep='\t', index_col=0)
    if tpm_df.empty:
        print("错误: TPM 矩阵为空", file=sys.stderr)
        sys.exit(1)

    # 解析 eggNOG 注释文件 (列: #query COG_category GOs ...)
    gene_cog = {}
    gene_go = {}

    # 找到 COG_category 和 GOs 列的索引
    with open(eggnog_file, 'r') as f:
        for line in f:
            if line.startswith('##'):
                continue
            if line.startswith('#query'):
                header_parts = line.strip().split('\t')
                try:
                    cog_idx = header_parts.index('COG_category')
                    go_idx = header_parts.index('GOs')
                except ValueError:
                    print("警告: eggNOG 文件中未找到 COG_category 或 GOs 列", file=sys.stderr)
                    cog_idx, go_idx = None, None
                break

    if cog_idx is None:
        print("警告: 无法定位 COG/GO 列", file=sys.stderr)
        pd.DataFrame().to_csv(output_cog, sep='\t')
        pd.DataFrame().to_csv(output_go, sep='\t')
        return

    with open(eggnog_file, 'r') as f:
        for line in f:
            if line.startswith('#'):
                continue
            parts = line.strip().split('\t')
            if len(parts) <= max(cog_idx, go_idx):
                continue
            gene_id = parts[0]
            # COG 分类 (如果为空则标记为 'S' = Function unknown)
            cog_cat = parts[cog_idx].strip() if parts[cog_idx].strip() and parts[cog_idx].strip() != '-' else 'S'
            gene_cog[gene_id] = cog_cat

            # GO 注释 (逗号分隔)
            go_str = parts[go_idx].strip()
            if go_str and go_str != '-':
                go_list = [g.strip() for g in go_str.split(',') if g.strip()]
                gene_go[gene_id] = go_list

    if not gene_cog and not gene_go:
        print("警告: eggNOG 文件中未找到功能注释信息", file=sys.stderr)

    # 找到 TPM 矩阵和注释的共同基因
    cog_series = pd.Series(gene_cog)
    common_genes = tpm_df.index.intersection(cog_series.index)

    if len(common_genes) == 0:
        print("警告: TPM 矩阵中的基因与 eggNOG 注释无交集", file=sys.stderr)
        # 生成空矩阵避免下游报错
        pd.DataFrame().to_csv(output_cog, sep='\t')
        pd.DataFrame().to_csv(output_go, sep='\t')
        print(f"生成了空的 COG/GO 矩阵")
        return

    tpm_filtered = tpm_df.loc[common_genes]

    # ---- 生成 COG 丰度矩阵 ----
    cog_abundance = {}
    for sample in tpm_filtered.columns:
        cog_tpm = tpm_filtered[sample].groupby(cog_series.loc[common_genes]).sum()
        cog_abundance[sample] = cog_tpm

    cog_df = pd.DataFrame(cog_abundance)
    cog_df.index.name = 'cog_category'
    cog_df.to_csv(output_cog, sep='\t')

    # ---- 生成 GO 丰度矩阵 ----
    # 如果一个基因有多个 GO 注释，将 TPM 值分配给所有 GO 项
    all_go_terms = set()
    for go_list in gene_go.values():
        all_go_terms.update(go_list)

    go_data = {go_term: {sample: 0.0 for sample in tpm_filtered.columns}
               for go_term in all_go_terms}

    for gene_id in common_genes:
        if gene_id in gene_go:
            for go_term in gene_go[gene_id]:
                for sample in tpm_filtered.columns:
                    go_data[go_term][sample] += tpm_filtered.loc[gene_id, sample]

    go_df = pd.DataFrame(go_data).T
    go_df.index.name = 'go_id'
    go_df.to_csv(output_go, sep='\t')

    print(f"生成功能丰度矩阵:")
    print(f"  TPM 基因数: {len(tpm_df)}")
    print(f"  已注释基因数: {len(common_genes)}")
    print(f"  COG 分类数: {len(cog_df)}")
    print(f"  GO 条目数: {len(go_df)}")
    print(f"  COG 矩阵: {output_cog}")
    print(f"  GO 矩阵: {output_go}")


def main():
    if len(sys.argv) != 5:
        print(__doc__)
        sys.exit(1)

    tpm_file = sys.argv[1]
    eggnog_file = sys.argv[2]
    output_cog = sys.argv[3]
    output_go = sys.argv[4]

    check_file_exists(tpm_file)
    check_file_exists(eggnog_file)

    generate_cog_go_matrices(tpm_file, eggnog_file, output_cog, output_go)


if __name__ == "__main__":
    safe_main(main)()
