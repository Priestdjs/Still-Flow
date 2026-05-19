# 宏转录组分析流程 — 待办事项

> 更新: 2026-05-20

---

## 一、当前全流程状态

```
QC  →  DeRibo  →  [BBNorm]  →  Guide0  →  Func  →  Net
 ✓       ✓         待修         ✗        待跑      待跑
```

- **QC + DeRibo**: 已完成（10 个样本的 trimmed + 去 rRNA reads 就绪）
- **BBNorm**: 规则已集成，但 R1/R2 独立归一化后 reads 数不对称，已加 repair.sh 修复，待重新跑通
- **Guide0**: MEGAHIT → Prodigal → CD-HIT → 泛基因集，依赖 BBNorm 修好后重跑
- **Func**: Salmon 定量 + eggNOG 注释 + COG/GO/KO 丰度矩阵
- **Net**: 共表达网络 + GraphSAGE + 模块发现 + 可视化

---

## 二、待完成任务

### 1. BBNorm + Guide0 跑通

**当前阻塞点**: BBNorm 独立处理 R1/R2 导致 reads 数不对称，MEGAHIT `-1`/`-2` 配对模式崩溃。

**已修复**: guide0.rules 中加入 `repair.sh` 修复配对。

**操作**:
```bash
cd /home/heaven/rna
# 清旧结果并重跑
rm -rf results/assembly results/gene_prediction results/nr_genecatalog \
       results/genecatalog results/bbnorm
snakemake -s workflow/snakefile guide0_targets --cores 4 --use-conda --rerun-triggers mtime
```

**预期**: BBNorm(~15min) → repair(~5min) → MEGAHIT(20min) → Prodigal → CD-HIT → 泛基因集

**需关注**: 当前数据深度低（~440K reads/样本），组装量预期 1.5-3MB，BBNorm 可能将其提升至 2-4MB。

---

### 2. Func 模块重跑

**前置**: Guide0 完成（需要 `pangenome.aa`、`pangenome.ffn`）

**操作**:
```bash
snakemake -s workflow/snakefile func_targets --cores 4 --use-conda --rerun-triggers mtime
```

**注意事项**:
- eggNOG 数据库在 `/home/heaven/miniconda3/lib/python3.13/site-packages/data/`（48GB）
- func.rules 中 eggnog_annotate 使用 wrapper 脚本 `/home/heaven/rna/scripts/run_eggnog.sh`
- 如果 emapper 版本变化，wrapper 脚本可能需要调整

---

### 3. Net 模块重跑

**前置**: Func 完成（需要 TPM 矩阵 + eggNOG 注释）

**操作**:
```bash
snakemake -s workflow/snakefile net_targets --cores 4 --use-conda --rerun-triggers mtime
```

---

### 4. 全流程一键跑通

```bash
# 干跑预览
snakemake -s workflow/snakefile -n --use-conda

# 实际运行
snakemake -s workflow/snakefile --cores 4 --use-conda
```

---

## 三、已修复的问题（备忘）

| # | 问题 | 修复 | 文件 |
|---|------|------|------|
| 1 | eggNOG `--iterate` 导致 diamond 在 8.7GB 数据库上跑数小时 | wrapper 脚本用 `--fast` 模式直接跑 diamond | `scripts/run_eggnog.sh` |
| 2 | eggNOG 数据库在 conda env 重建后丢失 | `--data_dir` 指向 base conda 的稳定路径 | `func.rules` |
| 3 | `functional_features.py` `skiprows=4` 跳过数据行 | 改为不跳过 | `net_module/functional_features.py` |
| 4 | eggNOG 注释有重复索引，`egg.loc[gene_id]` 返回 Series | 用 `~egg.index.duplicated(keep="first")` 去重 | `net_module/functional_features.py` |
| 5 | `generate_cog_abundance.py` 找不到 COG_category 列 | 同上修复 | `net_module/functional_features.py` |
| 6 | 模块发现时 enrichment 为空，输出文件缺失 | modules.py 改为总是输出文件 | `net_module/modules.py` |
| 7 | 可视化时 `module_top_terms.tsv` 为空导致 `EmptyDataError` | 捕获异常，创建空白占位图 | `network_visualization.py`, `visualize.py` |
| 8 | `--sens_mode` 参数名错误 | 改为 `--sensmode` | `func.rules` |
| 9 | `assembly_qc` 找不到 `scripts` 模块 | 加 `PYTHONPATH` 和绝对路径 | `guide0.rules` |
| 10 | BBNorm 配对模式因 R1/R2 reads 数不一致崩溃 | 改为分别处理 + `repair.sh` 修复配对 | `guide0.rules` |

---

## 四、数据限制

| 问题 | 影响 | 建议 |
|------|------|------|
| 测序深度低（~440K reads/样本，HiSeq 2000, 2017） | 组装仅 1.6MB，注释率 2.2% | 换深度数据（如 PRJNA968016，~3700 万 reads/样本） |
| metadata 初始全为 GRM | 无法区分对照/处理 | 已修正为 Contaminated/NonContaminated |
| 6 污染 vs 4 对照（非 1:1） | 统计分析效力有限 | 野外实验常态，可考虑增加样本 |

---

## 五、推荐后续

1. **短期**: 跑通 BBNorm + Guide0 + Func + Net 全流程
2. **中期**: 换深度数据验证 BBNorm 分层组装效果
3. **长期**: 实现 `comparison` 模式（对照 vs 处理差异网络比较）
