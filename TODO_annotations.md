# 注释任务待办

> 创建时间: 2026-06-06
> 状态: b7hd3dp1m 正在运行

## 背景

双轨 pipeline 需要对三个基因子集做 eggNOG 注释：

| 子集 | 基因数 | 注释模式 | 说明 |
|------|--------|----------|------|
| all_hvg | 2500 | HMM (`-d Bacteria`) | Track A，全基因方差 top2500 |
| coding_hvg | 2500 | HMM (`-d Bacteria`) | Track B，CDS 方差 top2500 |
| all_coding | ~60K | Diamond | Track B 背景，复用已有 `pangenome_annotations.tsv` 或重新 Diamond |

## HMM 失败根因

已定位并修复。`run_eggnog.sh` 中 HMM 模式的 `-d` 参数必须传**短名**（如 `Bacteria`），不能传完整路径。

emapper.py 内部逻辑:
```python
# hmmer_setup.py 第38行
if db in get_hmmer_databases():  # get_hmmer_databases() 返回 ['Bacteria']
    # SETUP_TYPE_EGGNOG → 自动拼路径
else:
    # SETUP_TYPE_CUSTOM → 用原始 -d 值，但后续标注步骤会跳过
```

修复前: `-d /path/to/data/hmmer/Bacteria/Bacteria.hmm` → SETUP_TYPE_CUSTOM → 标注跳过
修复后: `-d Bacteria` → SETUP_TYPE_EGGNOG → 搜索+标注都正常

## HMM 数据库

`/home/heaven/miniconda3/lib/python3.13/site-packages/data/hmmer/Bacteria/`
- 仅有 `Bacteria`，无 `Archaea` 和 `Eukaryota`
- 土壤宏转录组细菌占主导，暂时够用
- 如需补全: `download_eggnog_data.py -H -y`

## 当前进度

任务 ID: `b7hd3dp1m`
命令: `python scripts/net_module/pipeline.py --design dual --threads 16`
输出: `results/network_dual/`

流水线步骤:
1. ✅ 加载 TPM
2. ✅ 双轨过滤
3. 🟡 eggNOG 注释 (all_hvg HMM → coding_hvg HMM → all_coding Diamond)
4. ⏳ 功能特征构建
5. ⏳ 共表达网络
6. ⏳ GraphSAGE 嵌入
7. ⏳ 模块发现 + 富集
8. ⏳ 可视化出图
