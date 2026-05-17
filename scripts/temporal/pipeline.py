"""
端到端流水线 - 宏转录组时间序列群落状态预测

完整流程编排:
  step1 → 数据预处理 (过滤/标准化/聚合)
  step2 → 滑动窗口网络构建
  step3 → 多维特征提取 (群落+网络+GraphSAGE)
  step4 → UMAP降维 + 状态聚类
  step5 → LSTM时序预测 + 评估

使用方法:
  # 用模拟数据运行完整流程
  python scripts/temporal/pipeline.py --simulate --mode full

  # 用真实数据运行
  python scripts/temporal/pipeline.py \
      --species data/simulated/species_table.csv \
      --metadata data/simulated/metadata.csv \
      --mode full

  # 只跑到特征提取 (查看特征, 不训练模型)
  python scripts/temporal/pipeline.py --simulate --mode features
"""

import sys
import argparse
import yaml
from pathlib import Path
import numpy as np
import pandas as pd

# 把项目scripts目录加入路径
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))

from temporal.simulate_data import simulate_expression
from temporal.preprocessing import preprocess
from temporal.network import build_sliding_window_networks, build_global_network
from temporal.features import extract_all_features
from temporal.state_detection import run_state_detection
from temporal.predictor import run_prediction


class TemporalPipeline:
    """
    时间序列群落状态预测流水线。

    设计理念:
      - 所有参数可通过字典或YAML文件配置
      - 每个步骤独立运行, 可单独调试
      - 中间结果可保存和加载
    """

    def __init__(self, config: dict):
        self.config = config
        self.results = {}  # 存储每一步的中间结果

    def run_preprocessing(self, species_path: str, metadata_path: str) -> dict:
        """Step 1: 数据预处理"""
        cfg_pre = self.config.get("preprocessing", {})
        print("\n" + "=" * 60)
        print("  STEP 1/5: 数据预处理")
        print("=" * 60)

        result = preprocess(
            species_path=species_path,
            metadata_path=metadata_path,
            min_tpm=cfg_pre.get("min_tpm", 10.0),
            max_zero_frac=cfg_pre.get("max_zero_frac", 0.5),
            aggregate=True,
        )
        self.results["preprocessing"] = result
        return result

    def run_network(self, preprocess_result: dict) -> list:
        """Step 2: 滑动窗口网络构建"""
        cfg_net = self.config.get("network", {})
        n_timepoints = preprocess_result["timepoint_norm"].shape[0]
        window_size = cfg_net.get("window_size", min(3, n_timepoints))

        print("\n" + "=" * 60)
        print(f"  STEP 2/5: 滑动窗口网络构建 (窗口={window_size})")
        print("=" * 60)

        if n_timepoints < 6:
            print("[策略] 时间点<6, 使用全局网络")
            networks = [build_global_network(
                preprocess_result["normalized"],
                r_threshold=cfg_net.get("r_threshold", 0.6),
                p_threshold=cfg_net.get("p_threshold", 0.05),
            )]
        else:
            networks = build_sliding_window_networks(
                timepoint_agg=preprocess_result["timepoint_agg"],
                normalized_table=preprocess_result["normalized"],
                metadata=preprocess_result["metadata"],
                window_size=window_size,
                r_threshold=cfg_net.get("r_threshold", 0.6),
                p_threshold=cfg_net.get("p_threshold", 0.05),
            )

        self.results["networks"] = networks
        return networks

    def run_features(self, preprocess_result: dict, networks: list) -> pd.DataFrame:
        """Step 3: 多维特征提取"""
        cfg_feat = self.config.get("features", {})

        print("\n" + "=" * 60)
        print("  STEP 3/5: 特征工程 (群落 + 网络 + GraphSAGE)")
        print("=" * 60)

        feature_matrix, gs_models = extract_all_features(
            species_table=preprocess_result["filtered"],
            networks=networks,
            graphsage_dim=cfg_feat.get("graphsage_dim", 32),
            graphsage_epochs=cfg_feat.get("graphsage_epochs", 100),
            use_graphsage=cfg_feat.get("use_graphsage", True),
        )

        self.results["feature_matrix"] = feature_matrix
        self.results["graphsage_models"] = gs_models
        return feature_matrix

    def run_state_detection(
        self, preprocess_result: dict
    ) -> dict:
        """Step 4: 状态检测"""
        cfg_state = self.config.get("state_detection", {})

        print("\n" + "=" * 60)
        print("  STEP 4/5: 状态划分 (UMAP + K-means)")
        print("=" * 60)

        result = run_state_detection(
            timepoint_norm=preprocess_result["timepoint_norm"],
            n_states=cfg_state.get("n_states", 3),
            output_dir=self.config.get("output_dir", "results/temporal"),
        )

        self.results["state_detection"] = result
        return result

    def run_prediction(
        self, feature_matrix: pd.DataFrame, state_result: dict
    ) -> dict:
        """Step 5: 时序预测"""
        cfg_pred = self.config.get("prediction", {})

        print("\n" + "=" * 60)
        print("  STEP 5/5: 时序预测 (LSTM)")
        print("=" * 60)

        result = run_prediction(
            feature_matrix=feature_matrix,
            state_labels=state_result["state_labels"],
            window_size=cfg_pred.get("window_size", 3),
            model_type=cfg_pred.get("model_type", "lstm"),
            output_dir=self.config.get("output_dir", "results/temporal"),
        )

        self.results["prediction"] = result
        return result

    def run_full(self, species_path: str, metadata_path: str) -> dict:
        """运行完整流水线"""
        # Step 1
        pre = self.run_preprocessing(species_path, metadata_path)

        # Step 2
        nets = self.run_network(pre)

        # Step 3
        features = self.run_features(pre, nets)

        # Step 4
        states = self.run_state_detection(pre)

        # Step 5
        pred = self.run_prediction(features, states)

        self._print_summary(pred)
        return self.results

    def _print_summary(self, pred_result: dict):
        """打印分析摘要"""
        print("\n" + "=" * 60)
        print("  分析完成 - 摘要")
        print("=" * 60)
        acc = pred_result.get("accuracy", 0)
        print(f"  测试准确率: {acc:.2%}")
        print(f"  模型类型: {self.config.get('prediction', {}).get('model_type', 'lstm')}")

        n_feat = self.results.get("feature_matrix", pd.DataFrame()).shape[1]
        n_nets = len(self.results.get("networks", []))
        print(f"  特征维度: {n_feat} (含GraphSAGE嵌入)")
        print(f"  构建网络: {n_nets} 张 (滑动窗口)")
        print(f"  输出目录: {self.config.get('output_dir', 'results/temporal')}/")


def get_default_config() -> dict:
    """默认配置"""
    return {
        "preprocessing": {
            "min_tpm": 10.0,
            "max_zero_frac": 0.5,
        },
        "network": {
            "window_size": 3,
            "r_threshold": 0.6,
            "p_threshold": 0.05,
        },
        "features": {
            "use_graphsage": True,
            "graphsage_dim": 32,
            "graphsage_epochs": 100,
        },
        "state_detection": {
            "n_states": 3,
        },
        "prediction": {
            "window_size": 3,
            "model_type": "lstm",
        },
        "output_dir": "results/temporal",
    }


def main():
    parser = argparse.ArgumentParser(
        description="宏转录组时间序列 - 群落状态预测"
    )
    parser.add_argument("--species", type=str, help="物种表CSV路径")
    parser.add_argument("--metadata", type=str, help="元数据CSV路径")
    parser.add_argument("--config", type=str, help="YAML配置文件路径")
    parser.add_argument("--simulate", action="store_true", help="使用模拟数据")
    parser.add_argument("--mode", choices=["full", "features", "states"],
                        default="full", help="运行模式")
    parser.add_argument("--out_dir", type=str, default="results/temporal",
                        help="输出目录")
    args = parser.parse_args()

    # 加载配置
    if args.config:
        with open(args.config) as f:
            config = yaml.safe_load(f)
    else:
        config = get_default_config()

    config["output_dir"] = args.out_dir
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    # 确定数据源
    if args.simulate:
        print(">>> 生成模拟数据...")
        species_table, metadata = simulate_expression(seed=42)
        sim_dir = Path(args.out_dir) / "simulated"
        sim_dir.mkdir(parents=True, exist_ok=True)
        species_path = str(sim_dir / "species_table.csv")
        metadata_path = str(sim_dir / "metadata.csv")
        species_table.to_csv(species_path)
        metadata.to_csv(metadata_path, index=False)
    elif args.species and args.metadata:
        species_path = args.species
        metadata_path = args.metadata
    else:
        print("请指定 --species/--metadata 或使用 --simulate")
        sys.exit(1)

    # 运行流水线
    pipe = TemporalPipeline(config)

    if args.mode == "full":
        pipe.run_full(species_path, metadata_path)
    elif args.mode == "features":
        pre = pipe.run_preprocessing(species_path, metadata_path)
        nets = pipe.run_network(pre)
        features = pipe.run_features(pre, nets)
        print("\n[特征矩阵] 保存到 results/temporal/feature_matrix.csv")
        features.to_csv(Path(args.out_dir) / "feature_matrix.csv")
    elif args.mode == "states":
        pre = pipe.run_preprocessing(species_path, metadata_path)
        states = pipe.run_state_detection(pre)
        print("\n[状态标签]")
        for tp, label in sorted(states["state_labels"].items()):
            print(f"  {tp}: State {label}")


if __name__ == "__main__":
    main()
