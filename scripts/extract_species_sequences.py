#!/usr/bin/env python3
"""
从 pangenome.aa 中提取指定基因的蛋白序列, 输出供 eggNOG 注释使用。

用法:
  python scripts/extract_species_sequences.py \
      --species_table results/network/species_table_filtered.tsv \
      --pangenome_aa results/genecatalog/pangenome.aa \
      --output results/annotation/eggnog/species_query.faa
"""

import argparse
import sys
from pathlib import Path


def extract(pangenome_aa: str, gene_ids: set, output: str):
    written = 0
    with open(pangenome_aa) as fin, open(output, "w") as fout:
        extract_flag = False
        for line in fin:
            if line.startswith(">"):
                gene_id = line[1:].split()[0]
                if gene_id in gene_ids:
                    fout.write(line)
                    extract_flag = True
                    written += 1
                else:
                    extract_flag = False
            elif extract_flag:
                fout.write(line)

    print(f"提取完成: {written}/{len(gene_ids)} 个基因序列 → {output}")


def main():
    parser = argparse.ArgumentParser(description="从 pangenome 提取指定基因的蛋白序列")
    parser.add_argument("--species_table", required=True, help="species_table (sample×gene)")
    parser.add_argument("--pangenome_aa", required=True, help="pangenome 蛋白序列")
    parser.add_argument("--output", required=True, help="输出 FASTA 文件")
    args = parser.parse_args()

    import pandas as pd
    sp = pd.read_csv(args.species_table, sep="\t", index_col=0)
    gene_ids = set(sp.columns)
    print(f"物种表基因数: {len(gene_ids)}, 从 {args.pangenome_aa} 提取序列")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    extract(args.pangenome_aa, gene_ids, args.output)


if __name__ == "__main__":
    main()
