"""
模拟数据生成器 - 生成具有真实生态学结构的宏转录组时间序列数据

模拟逻辑:
  - 100个物种按功能分为4个"生态功能群"
  - 每个功能群在不同阶段有特定的表达模式（高/低/波动）
  - 3个生物学重复，14个时间点 (模拟拟南芥5周生命周期)
  - 包含物种间的协同/竞争关系（用于后续网络构建的ground truth）
  - 输出符合真实TPM矩阵的特征: 稀疏、长尾分布、重复间变异

使用方法:
  python scripts/temporal/simulate_data.py --out_dir data/simulated/
  python scripts/temporal/simulate_data.py --n_species 200 --n_timepoints 20 --out_dir data/simulated/
"""

import numpy as np
import pandas as pd
from pathlib import Path
import argparse


def simulate_expression(
    n_species: int = 100,
    n_timepoints: int = 14,
    n_replicates: int = 3,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    生成模拟的宏转录组TPM矩阵。

    设计思路:
    - 将物种分为K个功能群, 每个功能群有自己的表达模式(正弦波/Gamma分布)
    - 加入物种间相关性（模拟生态互作）
    - 加入生物学重复间的随机变异
    - 最终输出为标准TPM格式（值域0~1e5, 高度稀疏）

    返回:
        species_table: 样本×物种矩阵 (TPM)
        metadata: 样本元数据 (SampleID, Timepoint, Replicate, Group)
    """
    rng = np.random.default_rng(seed)

    # ───────────────────────────────────────────
    # 1. 生成样本元数据
    # ───────────────────────────────────────────
    samples = []
    for t in range(1, n_timepoints + 1):
        for rep in range(1, n_replicates + 1):
            samples.append({
                "SampleID": f"T{t}_R{rep}",
                "Timepoint": f"T{t:02d}",
                "TimepointIdx": t,
                "Replicate": rep,
                "Group": "treatment",
            })
    metadata = pd.DataFrame(samples)

    # ───────────────────────────────────────────
    # 2. 将物种分配到功能群
    # ───────────────────────────────────────────
    n_groups = 5
    species_per_group = n_species // n_groups
    group_assignments = np.repeat(np.arange(n_groups), species_per_group)
    # 剩余物种随机分配
    remainder = n_species - len(group_assignments)
    if remainder > 0:
        group_assignments = np.concatenate([
            group_assignments,
            rng.choice(n_groups, size=remainder),
        ])
    rng.shuffle(group_assignments)

    # ───────────────────────────────────────────
    # 3. 每个功能群定义一个表达模式模板
    #    用正弦波 + 噪声模拟时间动态
    # ───────────────────────────────────────────
    x = np.linspace(0, 1, n_timepoints)  # 归一化时间轴

    def pattern_early_high(x, phase=0):
        """早期高表达, 随发育逐渐下降 (根定殖早期功能群)"""
        return np.exp(-3 * x) * (1 + 0.1 * np.sin(10 * x + phase))

    def pattern_late_high(x, phase=0):
        """晚期高表达 (衰老相关功能群)"""
        return np.exp(-3 * (1 - x)) * (1 + 0.1 * np.sin(10 * x + phase))

    def pattern_mid_peak(x, phase=0):
        """中期高峰 (抽薹期相关功能群)"""
        return np.exp(-10 * (x - 0.5) ** 2) * (1.2 + 0.1 * np.sin(8 * x + phase))

    def pattern_constant(x, phase=0):
        """相对恒定, 有轻微波动 (持家功能群)"""
        return 1 + 0.3 * np.sin(4 * np.pi * x + phase)

    def pattern_fluctuating(x, phase=0):
        """不规则波动 (应激响应功能群)"""
        return 0.5 + 0.5 * np.sin(6 * np.pi * x + phase) + 0.2 * np.sin(15 * x)

    group_patterns = {
        0: pattern_early_high,
        1: pattern_late_high,
        2: pattern_mid_peak,
        3: pattern_constant,
        4: pattern_fluctuating,
    }

    # ───────────────────────────────────────────
    # 4. 生成基础表达矩阵 (物种 × 时间点)
    # ───────────────────────────────────────────
    base_expr = np.zeros((n_species, n_timepoints))
    species_names = [f"SP{i:04d}" for i in range(n_species)]

    for i in range(n_species):
        grp = group_assignments[i]
        pattern_fn = group_patterns.get(grp, pattern_constant)
        # 每个物种有随机相位和振幅
        phase = rng.uniform(0, 2 * np.pi)
        amplitude = 10 ** rng.uniform(0, 3)  # TPM 范围 1~1000 (基值)
        noise_level = rng.uniform(0.1, 0.3)
        pattern = pattern_fn(x, phase) * amplitude
        pattern += rng.normal(0, np.abs(pattern) * noise_level)  # 加噪声
        pattern = np.maximum(pattern, 0.1)  # 保底最小值
        base_expr[i, :] = pattern

    # ───────────────────────────────────────────
    # 5. 引入物种间相关性 (模拟生态互作关系)
    # ───────────────────────────────────────────
    n_pairs = n_species // 3  # 约1/3的物种参与互动
    for _ in range(n_pairs):
        i, j = rng.choice(n_species, size=2, replace=False)
        corr_strength = rng.choice([0.7, -0.6, 0.8, -0.5])  # 正/负相关
        # 让物种j的时间序列部分跟随物种i
        base_expr[j, :] = (base_expr[j, :] * 0.3 +
                           base_expr[i, :] * corr_strength * 0.7 +
                           rng.normal(0, 0.5, n_timepoints))
        base_expr[j, :] = np.maximum(base_expr[j, :], 0.1)

    # ───────────────────────────────────────────
    # 6. 添加生物学重复变异
    #    - 重复间CV约 5%-15%
    #    - 引入少量dropout事件 (模拟RNA-seq的稀疏性)
    # ───────────────────────────────────────────
    n_total = n_species * n_timepoints * n_replicates
    expr_flat = np.zeros(n_total, dtype=np.float32)

    idx = 0
    for t in range(n_timepoints):
        for rep in range(n_replicates):
            # 重复间随机乘性噪声
            rep_scale = 10 ** rng.normal(0, 0.05)
            # 每个物种独立的重复变异
            species_noise = rng.lognormal(mean=0, sigma=0.1, size=n_species)
            replicate_expr = base_expr[:, t] * species_noise * rep_scale

            # Dropout: 对低表达基因随机设零
            low_mask = replicate_expr < 5
            dropout_prob = rng.uniform(0.0, 0.4, size=n_species)
            dropout_mask = low_mask & (rng.random(n_species) < dropout_prob)
            replicate_expr[dropout_mask] = 0.0

            expr_flat[idx:idx + n_species] = replicate_expr
            idx += n_species

    # 重塑为 (样本, 物种)
    expr_matrix = expr_flat.reshape(n_total // n_species, n_species)

    # ───────────────────────────────────────────
    # 7. 构造DataFrame
    # ───────────────────────────────────────────
    sample_ids = [s["SampleID"] for s in samples]
    species_table = pd.DataFrame(
        expr_matrix,
        index=sample_ids,
        columns=species_names,
    )
    species_table.index.name = "Sample"

    # 随机稀疏化顶部: 让约30%的值变为0 (模拟真实TPM的稀疏性)
    sparse_mask = rng.random(species_table.shape) < 0.3
    species_table[sparse_mask] = 0.0

    # 确保每一列至少有少量非零值
    for col in species_table.columns:
        if (species_table[col] > 0).sum() == 0:
            species_table.loc[species_table.sample(1).index[0], col] = 1.0

    # 保留全零比例
    total_zeros = (species_table == 0).sum().sum()
    total_vals = species_table.size
    print(f"[模拟数据] 稀疏度: {total_zeros / total_vals:.1%} ({total_zeros}/{total_vals} 为零)")

    return species_table, metadata


def main():
    parser = argparse.ArgumentParser(description="生成模拟宏转录组时间序列数据")
    parser.add_argument("--n_species", type=int, default=100, help="物种/基因数量")
    parser.add_argument("--n_timepoints", type=int, default=14, help="时间点数量")
    parser.add_argument("--n_replicates", type=int, default=3, help="每个时间点生物学重复数")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--out_dir", type=str, default="data/simulated", help="输出目录")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    species_table, metadata = simulate_expression(
        n_species=args.n_species,
        n_timepoints=args.n_timepoints,
        n_replicates=args.n_replicates,
        seed=args.seed,
    )

    # 保存
    species_table.to_csv(out_dir / "species_table.csv")
    metadata.to_csv(out_dir / "metadata.csv", index=False)

    print(f"\n物种表: {species_table.shape[0]} 样本 × {species_table.shape[1]} 物种")
    print(f"元数据: {len(metadata)} 条记录")
    print(f"时间点: {metadata['Timepoint'].nunique()} 个, "
          f"每点 {metadata['Replicate'].nunique()} 重复")
    print(f"数据已保存至: {out_dir}/")
    print(species_table.iloc[:5, :5])


if __name__ == "__main__":
    main()
