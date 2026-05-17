"""
Net 模块 — 基于功能共表达网络的群落组织原理解析

方法论（策略一）:
  1. 从表达数据构建共表达网络（Spearman 相关）
  2. 从 eggNOG 注释 (COG+GO+KEGG_ko) 构建基因功能特征向量
  3. 用 GraphSAGE 在图结构上传播功能特征
     → 每个基因获得一个"功能×结构"的 32 维嵌入向量
  4. 嵌入聚类 → 发现功能模块（模块 = 功能相似 + 表达协同的基因群）
  5. 分析功能模块：通路富集、模块间桥梁基因、枢纽基因

模块:
  functional_features : 从注释文件构建基因功能特征向量
  graphsage          : 训练 GraphSAGE，生成节点嵌入
  modules            : 嵌入聚类 + 功能模块分析 + 富集检验
  visualize          : 嵌入空间可视化 + 模块网络图
  pipeline           : 流程编排，按实验设计（comparison/timeseries/single）选择路径
"""

__version__ = "2.0.0"
__strategy__ = "functional_coexpression_graphsage"
