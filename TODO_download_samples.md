# 待下载样本清单

## 数据来源

- **BioProject**: PRJNA390655
- **研究内容**: 柳树根际土壤宏转录组 (willow rhizosphere metatranscriptome)
- **测序策略**: RNA-Seq, PAIRED-end, Illumina HiSeq 2000
- **读长**: 200-250 bp
- **样本总数**: 10（已下载 4 个，待下载 6 个）

---

## ✅ 已下载

| SRR | Library | reads | 文件大小 |
|-----|---------|-------|----------|
| SRR6324907 | GRM_69 | 885,124 | 2 × 138M |
| SRR6324912 | GRM_40 | 1,071,338 | 2 × 141M |
| SRR6324957 | GRM_52 | 915,630 | 2 × 121M |
| SRR6324971 | GRM_04 | 2,021,754 | 2 × 314M |

---

## ⬜ 待下载

| # | SRR | Library | 预计 reads 数 | 预计大小 |
|---|-----|---------|-------------|----------|
| 1 | SRR6324890 | GRM_51 | ~1,066,430 | ~150MB × 2 |
| 2 | SRR6324897 | GRM_44 | ~1,052,658 | ~150MB × 2 |
| 3 | SRR6324910 | GRM_05 | ~1,181,219 | ~170MB × 2 |
| 4 | SRR6324942 | GRM_02 | ~1,092,734 | ~150MB × 2 |
| 5 | SRR6324965 | GRM_38 | ~1,044,983 | ~150MB × 2 |
| 6 | SRR6324970 | GRM_66 | ~1,116,069 | ~160MB × 2 |

**预计总下载量**: ~1.8 GB (.fastq) / ~300 MB (.fastq.gz)

---

## 下载命令

```bash
cd /home/heaven/rna/data/raw

# 逐个下载（每个约 10-15 分钟）
for srr in SRR6324890 SRR6324897 SRR6324910 SRR6324942 SRR6324965 SRR6324970; do
  echo "[$(date +%H:%M)] Downloading $srr..."
  fasterq-dump $srr --split-files -O . -t /tmp
  echo "[$(date +%H:%M)] Done: $srr"
done

# 压缩
gzip SRR632*.fastq
```

---

## 下载完成后

告诉我，我会：
1. 更新 `config/config.yaml` 中的 samples 列表
2. 清理旧 results，跑完整的 **QC → DeRibo → Guide0 → Func** 流程
