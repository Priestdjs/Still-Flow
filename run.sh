#!/bin/bash
# ============================================================
# 宏转录组分析流程 — 一键运行脚本
# 适配 WSL2 15GB 内存环境
# ============================================================
# 用法:
#   bash run.sh           # 运行完整流程
#   bash run.sh qc        # 只运行QC模块
#   bash run.sh host      # 只运行Host模块
#   bash run.sh deribo    # 只运行DeRibo模块
#   bash run.sh guide0    # 只运行非参组装模块
#   bash run.sh func      # 只运行Func模块
#   bash run.sh net       # 只运行Net模块
#   bash run.sh dual_net  # 只运行Dual-Net模块
#   bash run.sh -n        # 干跑 (dry-run), 只看不执行
# ============================================================
set -euo pipefail

cd "$(dirname "$0")"

SNAKEFILE="workflow/snakefile"
PROFILE="workflow/profile"   # 内置 cores=4, mem_mb=24576, use-conda
DRY_RUN=""

# 解析参数
TARGET=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        qc)       TARGET="qc_targets" ;;
        host)     TARGET="host_targets" ;;
        deribo)   TARGET="deribo_targets" ;;
        guide0)   TARGET="guide0_targets" ;;
        func)     TARGET="func_targets" ;;
        net)      TARGET="net_targets" ;;
        dual_net) TARGET="dual_net_targets" ;;
        -n)       DRY_RUN="-n" ;;
        *)        echo "未知参数: $1"; exit 1 ;;
    esac
    shift
done

CMD="snakemake -s $SNAKEFILE --profile $PROFILE"

if [ -n "$TARGET" ]; then
    CMD="$CMD $TARGET"
fi

if [ -n "$DRY_RUN" ]; then
    CMD="$CMD $DRY_RUN"
fi

echo "============================================"
echo "宏转录组分析流程"
echo "============================================"
echo "Snakefile : $SNAKEFILE"
echo "Profile   : $PROFILE (cores=4, mem_mb=24576, use-conda)"
echo "目标      : ${TARGET:-完整流程}"
echo "============================================"
echo ""
echo "执行: $CMD"
echo ""

exec $CMD
