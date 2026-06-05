#!/usr/bin/env python3
"""
从 pangenome 核苷酸序列中提取 CD-HIT 聚类后的代表序列。

CD-HIT 对 AA 序列聚类后，pangenome.aa 中仅保留代表序列。
此脚本将 pangenome_combined.ffn 过滤为只包含这些代表基因的 NT 序列，
确保 Salmon 索引与 eggNOG 注释使用相同的基因集。

用法:
  python scripts/filter_ffn_by_aa.py \
      pangenome_combined.ffn \
      pangenome.aa \
      pangenome.ffn
"""

import sys


def main():
    if len(sys.argv) != 4:
        print(f"用法: {sys.argv[0]} <combined.ffn> <pangenome.aa> <output.ffn>")
        sys.exit(1)

    ffn_input = sys.argv[1]
    aa_cdhit = sys.argv[2]
    ffn_output = sys.argv[3]

    # 读取 CD-HIT 聚类后的代表基因 ID
    cdhit_ids = set()
    with open(aa_cdhit) as f:
        for line in f:
            if line.startswith(">"):
                cdhit_ids.add(line[1:].split()[0])
    print(f"CD-HIT 代表基因数: {len(cdhit_ids)}")

    # 过滤 NT 序列
    kept = 0
    total = 0
    with open(ffn_input) as fin, open(ffn_output, "w") as fout:
        keep = False
        for line in fin:
            if line.startswith(">"):
                total += 1
                keep = line[1:].split()[0] in cdhit_ids
                if keep:
                    kept += 1
            if keep:
                fout.write(line)

    print(f"输入 NT 序列: {total}")
    print(f"保留 NT 序列: {kept}  ({kept / max(total, 1) * 100:.1f}%)")
    print(f"输出: {ffn_output}")


if __name__ == "__main__":
    main()
