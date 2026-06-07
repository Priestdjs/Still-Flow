#!/usr/bin/env python3
"""
基因过滤 + FASTA 提取 — 为 func 模块准备注释输入

Track B (前景): CDS → 方差 top2500 → coding_hvg
Track C  (背景): 全部 CDS → all_coding

用法:
  python scripts/prepare_dual_tracks.py \
      --tpm results/genecatalog/gene_tpm_matrix_filtered.tsv \
      --pangenome_aa results/genecatalog/pangenome.aa \
      --metadata data/metadata.csv \
      --out_dir results/network \
      --top_n 2500
"""

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))

import pandas as pd
from temporal.preprocessing import variance_filter, load_cds_genes


def extract_fasta(pangenome_aa: str, gene_set: set, output: str, label: str = ""):
    written = 0
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    with open(pangenome_aa) as fin, open(output, "w") as fout:
        keep = False
        for line in fin:
            if line.startswith(">"):
                gene_id = line[1:].split()[0]
                keep = gene_id in gene_set
                if keep:
                    fout.write(line)
                    written += 1
            elif keep:
                fout.write(line)
    tag = f"[{label}] " if label else ""
    print(f"  {tag}FASTA: {written}/{len(gene_set)} 条序列 → {output}")


def main():
    parser = argparse.ArgumentParser(description="基因过滤 + FASTA 提取")
    parser.add_argument("--tpm", required=True, help="gene×sample TPM 矩阵")
    parser.add_argument("--pangenome_aa", required=True, help="pangenome.aa 路径")
    parser.add_argument("--metadata", required=True, help="样本元数据")
    parser.add_argument("--out_dir", required=True, help="输出目录")
    parser.add_argument("--top_n", type=int, default=2500)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. 加载 TPM ──
    tpm_raw = pd.read_csv(args.tpm, sep="\t", index_col=0)
    meta = pd.read_csv(args.metadata)
    if len(set(tpm_raw.index) & set(meta["SampleID"])) > 0:
        tpm = tpm_raw.T  # sample×gene → gene×sample
    else:
        tpm = tpm_raw

    print(f"[输入] TPM: {tpm.shape[0]} 基因 × {tpm.shape[1]} 样本")

    # ── 2. CDS 识别 ──
    cds_set = load_cds_genes(args.pangenome_aa)
    cds_in_table = [g for g in tpm.index if g in cds_set]
    tpm_all_coding = tpm.loc[cds_in_table]
    all_coding_genes = cds_in_table
    print(f"[CDS交集] {len(cds_in_table)}/{len(cds_set)} 个 CDS 基因在表达矩阵中")

    # ── 3. coding_hvg: CDS → 方差 top2500 ──
    tpm_coding_hvg, coding_hvg_genes = variance_filter(tpm_all_coding, top_n=args.top_n)

    print(f"\n[过滤完成]")
    print(f"  coding_hvg: {len(coding_hvg_genes)} (前景)")
    print(f"  all_coding: {len(all_coding_genes)} (背景)")

    # ── 4. 保存基因列表 ──
    for key, genes in [("coding_hvg", coding_hvg_genes),
                        ("all_coding", all_coding_genes)]:
        gene_file = out_dir / f"{key}_genes.txt"
        with open(gene_file, "w") as f:
            for g in genes:
                f.write(g + "\n")
        print(f"[基因列表] {key}: {len(genes)} → {gene_file}")

    # ── 5. 保存 TPM 表 ──
    for key, tbl in [("coding_hvg", tpm_coding_hvg),
                      ("all_coding", tpm_all_coding)]:
        out_path = out_dir / f"tpm_{key}.tsv"
        tbl.to_csv(out_path, sep="\t")
        print(f"[TPM] {key}: {tbl.shape} → {out_path}")

    # ── 6. 提取 FASTA ──
    faa_dir = out_dir / "fa"
    faa_dir.mkdir(parents=True, exist_ok=True)

    extract_fasta(args.pangenome_aa, set(coding_hvg_genes),
                  str(faa_dir / "coding_hvg.faa"), label="coding_hvg")
    extract_fasta(args.pangenome_aa, set(all_coding_genes),
                  str(faa_dir / "all_coding.faa"), label="all_coding")

    print("\n[准备完成]")


if __name__ == "__main__":
    main()
