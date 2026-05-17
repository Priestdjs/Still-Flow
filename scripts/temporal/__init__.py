# 宏转录组时间序列分析 - 微生物群落状态预测
# 方法论：传统生态特征 + GraphSAGE图嵌入 + LSTM时序预测
#
# 模块一览:
#   simulate_data   : 生成模拟的宏转录组TPM矩阵（用于调试）
#   preprocessing   : 数据加载、低丰度过滤、标准化
#   network         : 滑动窗口Spearman相关网络构建
#   features        : 群落特征 + 网络特征 + GraphSAGE嵌入
#   state_detection : UMAP降维 + 状态聚类 + 轨迹可视化
#   predictor       : LSTM时序预测 + 评估
#   pipeline        : 端到端流程编排
#
# 使用方式:
#   python -m scripts.temporal.pipeline --config configs/temporal.yaml
#   或
#   from scripts.temporal.pipeline import TemporalPipeline
#   pipe = TemporalPipeline(config)
#   pipe.run()
