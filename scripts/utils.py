#!/usr/bin/env python3
"""
宏转录组分析流程 - 共享工具模块

提供所有脚本共用的函数，避免代码重复。
可以直接导入使用: from scripts.utils import parse_samples, check_file_exists, ...
"""

import sys
import os
from pathlib import Path


# ============================================================
# 路径和文件操作
# ============================================================

def check_file_exists(filepath, exit_on_missing=True):
    """
    检查文件是否存在。

    参数:
        filepath: 文件路径 (str 或 Path)
        exit_on_missing: 如果为 True，文件不存在时打印错误并退出程序

    返回:
        bool: 文件是否存在
    """
    path = Path(filepath)
    if not path.exists():
        if exit_on_missing:
            print(f"错误: 文件不存在: {filepath}", file=sys.stderr)
            sys.exit(1)
        return False
    return True


def ensure_dir(path):
    """
    确保目录存在，不存在则创建。

    参数:
        path: 目录路径 (str 或 Path)

    返回:
        Path: 创建的目录路径
    """
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_output_dir(output_path):
    """
    从输出文件路径获取目录并确保存在。

    参数:
        output_path: 输出文件路径

    返回:
        Path: 输出目录
    """
    out_dir = Path(output_path).parent
    ensure_dir(out_dir)
    return out_dir


# ============================================================
# 样本列表解析
# ============================================================

def parse_samples(samples_str):
    """
    解析逗号分隔的样本列表字符串。

    输入可以是以下格式:
        "sample1,sample2,sample3"
        "sample1, sample2, sample3"  (带空格)
        ["sample1", "sample2"]        (已经是列表)

    返回:
        list: 样本名称列表
    """
    if isinstance(samples_str, list):
        return [s.strip() for s in samples_str if s.strip()]
    return [s.strip() for s in samples_str.split(',') if s.strip()]


# ============================================================
# Salmon 定量文件解析
# ============================================================

def parse_salmon_quant_counts(sf_file):
    """
    解析 Salmon quant.sf 文件，提取基因计数 (NumReads)。

    参数:
        sf_file: quant.sf 文件路径

    返回:
        dict: {gene_id: count}
    """
    counts = {}

    if not Path(sf_file).exists():
        return counts

    with open(sf_file, 'r') as f:
        for line in f:
            if line.startswith('Name') or line.startswith('#'):
                continue
            parts = line.strip().split('\t')
            if len(parts) >= 5:
                gene_id = parts[0]
                try:
                    counts[gene_id] = int(float(parts[4]))
                except (ValueError, IndexError):
                    continue

    return counts


def parse_salmon_quant_tpms(sf_file):
    """
    解析 Salmon quant.sf 文件，提取 TPM 值。

    参数:
        sf_file: quant.sf 文件路径

    返回:
        dict: {gene_id: tpm}
    """
    tpms = {}

    if not Path(sf_file).exists():
        return tpms

    with open(sf_file, 'r') as f:
        for line in f:
            if line.startswith('Name') or line.startswith('#'):
                continue
            parts = line.strip().split('\t')
            if len(parts) >= 4:
                gene_id = parts[0]
                try:
                    tpms[gene_id] = float(parts[3])
                except (ValueError, IndexError):
                    continue

    return tpms


# ============================================================
# 通用错误处理和主函数包装
# ============================================================

def safe_main(main_func):
    """
    包装 main 函数的装饰器，提供统一的异常处理。

    用法:
        def main():
            ...

        if __name__ == "__main__":
            safe_main(main)()
    """
    def wrapper():
        try:
            main_func()
        except FileNotFoundError as e:
            print(f"错误: 文件未找到: {e}", file=sys.stderr)
            sys.exit(1)
        except ValueError as e:
            print(f"错误: 数值转换失败: {e}", file=sys.stderr)
            sys.exit(1)
        except KeyboardInterrupt:
            print("\n操作被用户中断", file=sys.stderr)
            sys.exit(130)
        except Exception as e:
            print(f"错误: 程序执行失败: {e}", file=sys.stderr)
            import traceback
            traceback.print_exc(file=sys.stderr)
            sys.exit(1)

    return wrapper
