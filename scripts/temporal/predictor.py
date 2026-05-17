"""
时序预测模块 - LSTM + 备选模型 (XGBoost/RandomForest)

核心任务:
  输入: 前 k 个连续时间点的特征向量
  输出: 预测第 k+1 个时间点的群落状态 (多分类)

关键设计决策:
  - 时序切分 (非随机切分): 前 70% 时间点训练, 后 30% 测试
  - 滑窗数据增强: [T1,T2,T3]→T4, [T2,T3,T4]→T5, ...
  - 多种模型可选: LSTM, GRU, XGBoost, RandomForest
  - 完整评估: 准确率, 混淆矩阵, 分类报告, 特征重要性

模型结构 (LSTM):
  Input: (batch, seq_len, n_features)
    → LSTM(hidden=128, layers=2)
    → Dropout(0.3)
    → Linear(hidden → n_classes)
  Output: class probabilities
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, Tuple
import warnings
warnings.filterwarnings("ignore")


# ============================================================
# 数据窗口化
# ============================================================

def create_sliding_windows(
    features: np.ndarray,
    labels: np.ndarray,
    window_size: int = 3,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    滑窗构建 (seq_len, n_features) 训练样本。

    示例: window_size=3
      [T1,T2,T3] → T4 状态
      [T2,T3,T4] → T5 状态
      ...

    参数:
        features: (n_timepoints, n_features) 特征矩阵
        labels: (n_timepoints,) 状态标签
        window_size: 用几个历史时间点预测下一个

    返回:
        X: (n_windows, window_size, n_features)
        y: (n_windows,) 标签 (类别)
    """
    n_tp = features.shape[0]
    if n_tp <= window_size:
        raise ValueError(f"时间点数({n_tp})必须 > 窗口大小({window_size})")

    X_list, y_list = [], []
    for i in range(n_tp - window_size):
        X_list.append(features[i:i + window_size])
        y_list.append(labels[i + window_size])

    X = np.array(X_list)
    y = np.array(y_list)

    print(f"[滑窗] {n_tp}个时间点 → {len(X_list)}个训练样本 "
          f"(窗口={window_size}, 特征数={features.shape[1]})")
    return X, y


def temporal_split(
    X: np.ndarray,
    y: np.ndarray,
    train_ratio: float = 0.7,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    时序切分: 前 train_ratio 的时间点用于训练, 后面的用于测试。

    这是关键: 不能用随机切分! 会泄露未来信息。
    """
    n = len(X)
    split_idx = int(n * train_ratio)

    X_train = X[:split_idx]
    y_train = y[:split_idx]
    X_test = X[split_idx:]
    y_test = y[split_idx:]

    print(f"[切分] 训练: {len(X_train)}样本, 测试: {len(X_test)}样本 (时序切分)")
    return X_train, X_test, y_train, y_test


# ============================================================
# LSTM 模型
# ============================================================

def _build_lstm(
    input_dim: int,
    n_classes: int,
    hidden_dim: int = 128,
    n_layers: int = 2,
    dropout: float = 0.3,
):
    """构建LSTM模型 (延迟torch导入)"""
    import torch
    import torch.nn as nn

    class StatePredictor(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(
                input_size=input_dim,
                hidden_size=hidden_dim,
                num_layers=n_layers,
                dropout=dropout if n_layers > 1 else 0,
                batch_first=True,
                bidirectional=False,
            )
            self.dropout = nn.Dropout(dropout)
            self.classifier = nn.Linear(hidden_dim, n_classes)

        def forward(self, x):
            # x: (batch, seq_len, input_dim)
            lstm_out, (h_n, c_n) = self.lstm(x)
            # 取最后一个时间步的输出
            last_hidden = lstm_out[:, -1, :]
            last_hidden = self.dropout(last_hidden)
            logits = self.classifier(last_hidden)
            return logits

    return StatePredictor()


def train_lstm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    n_classes: int,
    epochs: int = 200,
    batch_size: int = 8,
    lr: float = 0.001,
    patience: int = 30,
    verbose: bool = True,
) -> dict:
    """
    训练LSTM并评估。

    返回字典:
      - model: 训练好的PyTorch模型
      - history: 训练/验证loss历史
      - y_pred: 测试集预测标签
      - y_true: 测试集真实标签
      - accuracy: 测试准确率
    """
    import torch
    import torch.nn as nn

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[LSTM] 设备: {device}")

    input_dim = X_train.shape[2]
    model = _build_lstm(input_dim, n_classes).to(device)

    X_train_t = torch.tensor(X_train, dtype=torch.float).to(device)
    y_train_t = torch.tensor(y_train, dtype=torch.long).to(device)
    X_test_t = torch.tensor(X_test, dtype=torch.float).to(device)
    y_test_t = torch.tensor(y_test, dtype=torch.long).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=10
    )

    history = {"train_loss": [], "val_loss": []}
    best_val_loss = float("inf")
    best_state = None
    no_improve = 0

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        logits = model(X_train_t)
        loss = criterion(logits, y_train_t)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(X_test_t)
            val_loss = criterion(val_logits, y_test_t)

        history["train_loss"].append(loss.item())
        history["val_loss"].append(val_loss.item())
        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if verbose and (epoch + 1) % 50 == 0:
            print(f"  Epoch {epoch+1}/{epochs} | "
                  f"train_loss={loss.item():.4f} | val_loss={val_loss.item():.4f}")

        if no_improve >= patience:
            if verbose:
                print(f"  早停 @ epoch {epoch+1}")
            break

    # 恢复最佳模型
    model.load_state_dict(best_state)

    # 评估
    model.eval()
    with torch.no_grad():
        test_logits = model(X_test_t)
        y_pred = test_logits.argmax(dim=1).cpu().numpy()

    accuracy = (y_pred == y_test).mean()

    print(f"\n[LSTM评估] 测试准确率: {accuracy:.4f}")
    return {
        "model": model,
        "history": history,
        "y_pred": y_pred,
        "y_true": y_test,
        "accuracy": accuracy,
        "device": device,
    }


def train_xgboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict:
    """
    备选模型: XGBoost (适用于时间点较少的场景)。

    将滑窗样本展平为 (n_samples, window_size * n_features)。
    """
    try:
        import xgboost as xgb
    except ImportError:
        print("[XGBoost] 未安装, 跳过")
        return {}

    # 展平滑窗维度
    X_train_flat = X_train.reshape(X_train.shape[0], -1)
    X_test_flat = X_test.reshape(X_test.shape[0], -1)

    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="multi:softmax",
        random_state=42,
        eval_metric="mlogloss",
    )
    model.fit(
        X_train_flat, y_train,
        eval_set=[(X_test_flat, y_test)],
        verbose=False,
    )

    y_pred = model.predict(X_test_flat)
    accuracy = (y_pred == y_test).mean()

    print(f"[XGBoost评估] 测试准确率: {accuracy:.4f}")
    return {
        "model": model,
        "y_pred": y_pred,
        "y_true": y_test,
        "accuracy": accuracy,
    }


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Optional[list] = None,
    output_path: Optional[str] = None,
):
    """绘制混淆矩阵 (兼容新版matplotlib, 避免FixedLocator冲突)"""
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(y_true, y_pred)
    n = cm.shape[0]
    if class_names is None:
        class_names = [f"State {i}" for i in sorted(set(y_true))]

    import matplotlib
    matplotlib.use("Agg")  # 非交互模式
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.clear()  # 清除默认状态

    # 用 pcolormesh 避免 imshow 的 locator 问题
    cax = ax.pcolormesh(np.arange(n + 1), np.arange(n + 1), cm,
                        cmap="Blues", edgecolors="white", linewidth=1)
    ax.invert_yaxis()

    # 居中刻度标签
    ax.set_xticks(np.arange(n) + 0.5, labels=class_names)
    ax.set_yticks(np.arange(n) + 0.5, labels=class_names)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True", fontsize=12)
    ax.set_title("Confusion Matrix - State Prediction", fontsize=13, fontweight="bold")

    # 数值标注
    for i in range(n):
        for j in range(n):
            ax.text(j + 0.5, i + 0.5, str(cm[i, j]),
                   ha="center", va="center", fontsize=14,
                   color="white" if cm[i, j] > cm.max() / 2 else "black")

    plt.colorbar(cax, ax=ax)
    plt.tight_layout()

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"[绘图] 混淆矩阵已保存: {output_path}")

    return fig


def run_prediction(
    feature_matrix: pd.DataFrame,
    state_labels: dict,
    window_size: int = 3,
    model_type: str = "lstm",
    output_dir: str = "results/temporal",
) -> dict:
    """
    完整的预测流程: 数据准备 → 窗口化 → 训练 → 评估。

    参数:
        feature_matrix: (n_timepoints, n_features) 特征DataFrame
        state_labels: {时间点: 状态标签}
        window_size: 滑窗大小
        model_type: "lstm" 或 "xgboost"
        output_dir: 输出目录

    返回:
        result: 包含模型、预测、评估指标的字典
    """
    # 准备数据
    tp_list = list(feature_matrix.index)
    features = feature_matrix.values.astype(np.float32)

    # 填充NaN
    if np.isnan(features).any():
        print("[警告] 特征中存在NaN, 以0填充")
        features = np.nan_to_num(features, nan=0.0)

    # 标准化特征 (每个维度独立)
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    features = scaler.fit_transform(features)

    # 获取每个时间点的状态标签
    labels_arr = np.array([state_labels.get(tp, -1) for tp in tp_list])
    if -1 in labels_arr:
        bad_tps = [tp for tp, l in zip(tp_list, labels_arr) if l == -1]
        print(f"[错误] 时间点 {bad_tps} 没有状态标签, 请先运行 state_detection")

    # 窗口化
    X, y = create_sliding_windows(features, labels_arr, window_size=window_size)

    # 时序切分
    X_train, X_test, y_train, y_test = temporal_split(X, y)

    # 类别数
    n_classes = len(set(labels_arr))
    print(f"[预测] {n_classes}个类别, 类别分布: {dict(zip(*np.unique(y, return_counts=True)))}")

    # 训练
    print(f"\n{'='*50}")
    print(f"模型训练: {model_type.upper()}")
    print(f"{'='*50}")

    if model_type == "lstm":
        result = train_lstm(X_train, y_train, X_test, y_test, n_classes=n_classes)
    elif model_type == "xgboost":
        result = train_xgboost(X_train, y_train, X_test, y_test)
    else:
        raise ValueError(f"不支持的模型类型: {model_type}")

    # 混淆矩阵 - 保存为文本/CSV
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(result["y_true"], result["y_pred"])
    # 处理测试集可能不包含所有类别的情况
    actual_classes = sorted(set(list(result["y_true"]) + list(result["y_pred"])))
    n_actual = len(actual_classes)
    cm_df = pd.DataFrame(
        cm,
        index=[f"True_State{i}" for i in actual_classes],
        columns=[f"Pred_State{i}" for i in actual_classes],
    )
    cm_out = Path(output_dir) / "confusion_matrix.tsv"
    cm_df.to_csv(cm_out, sep="\t")
    print(f"[绘图] 混淆矩阵已保存: {cm_out}")

    # 尝试绘图 (如果 matplotlib 可用且版本兼容)
    try:
        fig = plot_confusion_matrix(
            result["y_true"], result["y_pred"],
            class_names=[f"State {i}" for i in range(n_classes)],
            output_path=str(Path(output_dir) / "confusion_matrix.pdf"),
        )
        result["figure"] = fig
    except Exception as e:
        print(f"[绘图] 混淆矩阵PDF生成跳过 (matplotlib兼容性问题): {e}")

    # 分类报告 (使用测试集中实际出现的类别)
    test_classes = sorted(set(list(result["y_true"]) + list(result["y_pred"])))
    from sklearn.metrics import classification_report
    cr = classification_report(result["y_true"], result["y_pred"],
                               labels=test_classes,
                               target_names=[f"State {i}" for i in test_classes],
                               zero_division=0)
    print(f"\n[分类报告]\n{cr}")

    result["classification_report"] = cr
    result["scaler"] = scaler
    result["window_size"] = window_size

    return result
