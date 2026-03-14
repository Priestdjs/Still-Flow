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
- fastp：质量过滤、接头去除
- MultiQC：汇总报告生成

### 2. DeRibo模块 (rRNA去除)
- SortMeRNA：基于数据库去除rRNA
- RiboDetector：机器学习二次筛查残留rRNA

### 3. Guide0模块 (非参组装) - 当前启用
- BBNorm：覆盖度归一化
- MEGAHIT/metaSPAdes：宏转录组组装
- Prodigal：基因预测
- EvidentialGene + CD-HIT：去冗余，构建泛基因集

### 4. Guide1模块 (含参组装) - 当前禁用
- MEGAHIT：宏基因组组装
- MetaBAT2/MaxBin2：分箱得到MAGs
- CheckM2：MAG质量评估
- GTDB-Tk：物种注释
- CoverM：MAG丰度计算

### 5. Func模块 (功能注释)
- Salmon：基因表达定量
- eggNOG-mapper：COG/GO功能注释
- DIAMOND：KEGG通路注释
- 生成计数/TPM矩阵及功能丰度矩阵

### 6. Net模块 (生态网络分析)
- FlashWeave：生态网络构建
- 网络拓扑分析、关键物种识别
- Louvain/Infomap模块检测
- 因果推断（可选）
- 可视化

## 样本配置

当前配置了 3 个样本：sample1, sample2, sample3
可通过修改 config/config.yaml 中的 samples 列表来增减样本。

## 输出结果

分析结果保存在 results/ 目录，包括：
- fastqc_raw/ - 原始数据质控报告
- trimmed/ - 过滤后的数据
- rrna_removed/ - 去rRNA后的数据
- normalized/ - 归一化数据
- assembly/ - 组装结果
- genecatalog/ - 泛基因集和表达矩阵
- annotation/ - 功能注释结果
- network/ - 网络分析结果

## 技术栈

- 工作流引擎：Snakemake
- 编程语言：Python + R
- 包管理：Conda
- 主要工具：FastQC, fastp, SortMeRNA, MEGAHIT, Prodigal, Salmon, eggNOG, DIAMOND, FlashWeave, GTDB-Tk, CheckM2 等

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
   - README.md 要详细清晰

### Git提交规范

- 每完成一个功能模块后创建一次 commit
- commit 信息要清晰描述完成的内容
- 建议的提交时机：
  - 完成 QC 模块后
  - 完成 DeRibo 模块后
  - 完成 Guide0/Guide1 模块后
  - 完成 Func 模块后
  - 完成 Net 模块后
  - 完成配置文件调整后
  - 完成脚本编写后
