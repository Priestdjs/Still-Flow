# RNA-seq Analysis Project

## 项目概述

这是一个基于 **Snakemake** 的**宏转录组（Metatranscriptomics）分析流程**，采用模块化设计，支持两种分析模式：
- **非参组装（guide0）**：无参考基因组的组装（当前启用）
- **含参组装（guide1）**：基于MAGs的参考基因组分析（当前禁用）

## 目录结构

```
rna_seq_analysis/
├── config/
│   └── config.yaml          # 主配置文件
├── workflow/
│   ├── snakefile            # 主工作流文件
│   ├── rules/               # 6个模块规则
│   │   ├── qc.rules         # 质控模块
│   │   ├── deribo.rules     # rRNA去除模块
│   │   ├── guide0.rules     # 非参组装模块
│   │   ├── guide1.rules     # 含参组装模块
│   │   ├── func.rules       # 功能注释模块
│   │   └── net.rules        # 网络分析模块
│   └── envs/                # Conda环境配置（6个）
├── data/                    # 原始数据目录
├── references/              # 参考数据库目录
├── results/                 # 分析结果输出目录
├── scripts/                 # Python/R脚本目录
└── logs/                    # 日志目录
```

## 6大分析模块

### 1. QC模块 (质量控制)
- FastQC：原始数据质量评估
- fastp：质量过滤、接头去除（自动检测接头序列）
- MultiQC：汇总报告生成

### 2. DeRibo模块 (rRNA去除)
- bowtie2：比对到 rRNA 数据库，保留未命中 reads

### 3. Guide0模块 (非参组装) - 当前启用
- MEGAHIT：宏转录组组装
- Prodigal：基因预测
- CD-HIT：样本水平去冗余 + 泛基因集聚类
- 自定义脚本 merge_pangenome.py：合并多样本，构建泛基因集

### 4. Guide1模块 (含参组装) - 当前禁用
- MEGAHIT：宏基因组组装
- MetaBAT2/MaxBin2：分箱得到MAGs
- CheckM2：MAG质量评估
- GTDB-Tk：物种注释
- CoverM：MAG丰度计算

### 5. Func模块 (功能注释)
- Salmon：基因表达定量
- eggNOG-mapper：COG/GO/KO 功能注释（KO 从 eggNOG KEGG_ko 列免费提取）
- 生成基因计数/TPM矩阵及COG/GO/KO功能丰度矩阵

### 6. Net模块 (生态网络分析) — 策略一：功能共表达网络
- Spearman 相关性建网（FDR 校正）
- 功能特征向量提取（COG + GO + KO）
- GraphSAGE 嵌入学习
- UMAP 降维 + 聚类 → 功能模块发现
- 功能富集分析 + 桥梁/枢纽基因识别
- 网络拓扑统计 + 关键物种识别
- 可视化（嵌入UMAP图 + 模块网络图 + 富集热图）

## 样本配置

当前配置了 3 个样本：sample1, sample2, sample3
可通过修改 config/config.yaml 中的 samples 列表来增减样本。

## 输出结果

分析结果保存在 results/ 目录，包括：
- fastqc_raw/ - 原始数据质控报告
- trimmed/ - 过滤后的数据
- rrna_removed/ - 去rRNA后的数据
- assembly/ - 组装结果
- gene_prediction/ - 基因预测结果
- nr_genecatalog/ - 样本水平去冗余基因集
- genecatalog/ - 泛基因集和表达矩阵（计数/TPM）
- indices/ - 索引文件（bowtie2 rRNA索引、Salmon定量索引）
- quantification/ - Salmon定量结果
- annotation/eggnog/ - 功能注释结果（COG/GO/KO丰度矩阵）
- network/ - 网络分析结果（共表达网络、GraphSAGE嵌入、功能模块、拓扑分析）

## 技术栈

- 工作流引擎：Snakemake
- 编程语言：Python + R
- 包管理：Conda
- 主要工具：FastQC, fastp, bowtie2, MEGAHIT, Prodigal, CD-HIT, Salmon, eggNOG-mapper, DIAMOND, Spearman, GraphSAGE, UMAP, PyTorch, GTDB-Tk, CheckM2 等

## 运行方法

### 基础命令

```bash
# 运行完整流程
snakemake -s workflow/snakefile -j 8 --use-conda

# 只运行 QC 模块
snakemake -s workflow/snakefile qc_targets -j 1 --use-conda
```

### 参数说明

- `-s workflow/snakefile`: 指定工作流文件
- `-j 8`: 使用 8 个核心并行执行
- `--use-conda`: **必须添加**，启用 Conda 环境管理

### 注意事项

- 每个规则文件中已通过 `conda:` 字段指定所需环境
- 但必须添加 `--use-conda` 参数才会真正激活 Conda 环境
- 首次运行时会自动创建 Conda 环境（需要联网下载依赖）

## 开发规范

### GitHub上传注意事项

1. **不要提交大型二进制文件**
   - 不要提交 `.snakemake/` 目录（conda环境）
   - 不要提交 `results/` 目录
   - 不要提交参考数据库（大文件）
   - 在 `.gitignore` 中忽略这些目录

2. **不要提交敏感信息**
   - 不要提交包含真实样本数据的文件
   - 不要在配置中硬编码绝对路径（使用相对路径或环境变量）

3. **代码规范**
   - 添加清晰的注释
   - 保持代码风格一致

### Git提交规范

- 每完成一个功能模块后创建一次 commit
- commit 信息要清晰描述完成的内容

### 模块对应关系

| 模块 | 规则文件 | 环境文件 | 脚本目录 |
|------|----------|----------|----------|
| QC | qc.rules | qc.yaml | scripts/ |
| DeRibo | deribo.rules | deribo.yaml | scripts/ |
| Guide0 | guide0.rules | guide0.yaml | scripts/ |
| Guide1 | guide1.rules | guide1.yaml | scripts/ |
| Func | func.rules | func.yaml | scripts/ |
| Net | net.rules | net.yaml | scripts/ |
