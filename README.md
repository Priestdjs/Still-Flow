# 宏转录组分析流程 (Metatranscriptomics Pipeline)

基于 Snakemake 的宏转录组分析流程，包含质控、宿主过滤、去 rRNA、非参组装、功能注释和共表达网络分析。

## 环境要求

- Linux 系统 (适配 WSL2, 15-32GB 内存)
- Conda (Miniconda/Anaconda)
- Snakemake (通过 conda 环境自动管理)

## 依赖工具

流程环境通过 Conda 自动管理 (`workflow/envs/*.yaml`)，用户需要手动准备以下数据：

| 依赖 | 用途 | 获取方式 |
|------|------|----------|
| Salmon | 转录本定量 | 下载 [Salmon](https://github.com/COMBINE-lab/salmon/releases) 放到 `salmon-latest_linux_x86_64/` |
| 宿主参考基因组 | bowtie2 去宿主 DNA | 放入 `references/host/host_genome.fa` |
| sortmeRNA 参考数据库 | 去 rRNA | 放入 `references/rrna/smr_v4.3_default_db.fasta` |
| eggNOG 数据库 | 功能注释 | `download_eggnog_data.py` 自动下载到 `references/eggnog/` |
| SRA 原始数据 | 测序 reads | 运行流程时通过 `prefetch`/`fastq-dump` 自动下载 |

## 快速开始

```bash
# 1. 克隆仓库
git clone <repo-url>
cd rna

# 2. 编辑样本配置
vim config/config.yaml

# 3. 下载外部依赖 (仅需一次)
# - 下载 Salmon 二进制到 salmon-latest_linux_x86_64/
# - 准备宿主参考基因组 references/host/host_genome.fa
# - 准备 sortmeRNA 数据库 references/rrna/

# 4. 运行完整流程
bash run.sh

# 5. 或只运行某个模块
bash run.sh qc       # 仅质控
bash run.sh host     # 仅去宿主
bash run.sh deribo   # 仅去rRNA
bash run.sh guide0   # 仅非参组装
bash run.sh func     # 仅功能注释
bash run.sh net      # 仅网络分析

# 6. 干跑预览 (不实际运行)
bash run.sh -n
```

## 模块说明

| 模块 | 规则文件 | 功能 |
|------|----------|------|
| **QC** | `workflow/rules/qc.rules` | FastQC 质量评估 + fastp 质控过滤 + MultiQC 汇总 |
| **Host** | `workflow/rules/host.rules` | bowtie2 比对去除宿主 DNA/RNA |
| **DeRibo** | `workflow/rules/deribo.rules` | sortmeRNA + RiboDetector 双重去 rRNA |
| **Guide0** | `workflow/rules/guide0.rules` | MEGAHIT 非参组装 + Prodigal 基因预测 + Salmon 定量 |
| **Func** | `workflow/rules/func.rules` | eggNOG-mapper 功能注释 + COG/GO/KO 丰度矩阵 |
| **Net** | `workflow/rules/net.rules` | Spearman 共表达网络 + GraphSAGE 嵌入 + UMAP 可视化 |
| Guide1 | `workflow/rules/guide1.rules` | 含参组装 (MetaBAT2 + CheckM2 + GTDB-Tk, 默认禁用) |

## 项目结构

```
rna/
├── run.sh                  # 一键运行脚本
├── config/
│   └── config.yaml         # 主配置文件 (样本、参数、模块开关)
├── workflow/
│   ├── snakefile           # Snakemake 主文件
│   ├── profile/            # Snakemake 配置文件 (cores, mem)
│   ├── rules/              # 各模块规则文件
│   └── envs/               # Conda 环境定义 yaml
├── scripts/                # Python/R 分析脚本
│   └── net_module/         # GraphSAGE 网络分析模块
├── data/                   # 原始数据 (不提交)
├── results/                # 分析结果 (不提交)
├── references/             # 参考数据库 (不提交)
└── logs/                   # 运行日志 (不提交)
```

## 配置文件

编辑 `config/config.yaml` 来设置:
- `samples`: SRA 样本列表
- `groups`: 实验分组 (用于组间比较)
- `analysis.mode`: 分析模式 (`non_reference` / `reference_based` / `both`)
- 各模块的参数和内存限制

## 致谢

本项目使用以下开源工具:
- [Snakemake](https://snakemake.github.io/)
- [fastp](https://github.com/OpenGene/fastp)
- [bowtie2](https://bowtie-bio.sourceforge.net/bowtie2/)
- [sortmeRNA](https://github.com/sortmerna/sortmerna)
- [RiboDetector](https://github.com/ziyuan-cheng/RiboDetector)
- [MEGAHIT](https://github.com/voutcn/megahit)
- [Salmon](https://github.com/COMBINE-lab/salmon)
- [eggNOG-mapper](https://github.com/eggnogdb/eggnog-mapper)
