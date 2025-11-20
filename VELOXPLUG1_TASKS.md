# VeloxPlug1 运行流程中的子任务

运行 `veloxplug1` 配置时，会按顺序执行以下 **8个子任务**：

## 完整任务列表（按执行顺序）

### 1. **`build_graphs`** - 图构建
- **位置**: `pidsmaker/preprocessing/build_graphs.py`
- **功能**: 
  - 从数据库读取事件数据
  - 按时间窗口构建NetworkX图
  - **边增强功能**（veloxplug1特有）：如果 `use_edge_augmentation: True`，会使用LLM进行边增强
- **输出**: 
  - 时间窗口图文件（保存在 `artifacts/preprocessing/<dataset>/build_graphs/<hash>/nx/graph_<day>/`）
  - `indexid2msg.pkl` - 节点ID到消息的映射
  - `split2nodes.pkl` - 数据集划分到节点的映射
- **依赖**: 无（第一个任务）

### 2. **`transformation`** - 图转换
- **位置**: `pidsmaker/preprocessing/transformation.py`
- **功能**: 
  - 对图进行转换（如无向化、DAG转换等）
  - veloxplug1中通常为 `used_methods: none`（不转换）
- **输出**: 转换后的图文件
- **依赖**: `build_graphs`

### 3. **`feat_training`** - Embedding训练
- **位置**: `pidsmaker/featurization/feat_training.py`
- **功能**: 
  - 训练节点特征embedding（如word2vec, doc2vec等）
  - 从图数据中提取文本特征并训练embedding模型
- **输出**: 
  - 训练好的embedding模型
  - 保存在 `artifacts/featurization/<dataset>/feat_training/<hash>/`
- **依赖**: `transformation`

### 4. **`feat_inference`** - Embedding推理
- **位置**: `pidsmaker/featurization/feat_inference.py`
- **功能**: 
  - 使用训练好的embedding模型为所有节点生成特征向量
  - 将节点文本特征转换为数值向量
- **输出**: 
  - 节点特征向量文件
  - 保存在 `artifacts/featurization/<dataset>/feat_inference/<hash>/`
- **依赖**: `feat_training`

### 5. **`graph_preprocessing`** - 图预处理
- **位置**: `pidsmaker/detection/graph_preprocessing.py`
- **功能**: 
  - 将NetworkX图转换为PyTorch Geometric格式
  - 执行批处理（global batching, intra graph batching, inter graph batching）
  - 邻居采样（如TGN last neighbor loader）
  - 节点重索引
  - 可选：保存预处理结果到磁盘（`save_on_disk`）
- **输出**: 
  - 预处理后的图数据（PyTorch格式）
  - 可选：`torch_graphs.pkl`（如果 `save_on_disk: True`）
- **依赖**: `feat_inference`

### 6. **`gnn_training`** - GNN训练
- **位置**: `pidsmaker/detection/gnn_training.py` → `training_loop.py`
- **功能**: 
  - 构建GNN模型（encoder + decoder）
  - 训练模型（同时训练encoder和decoder）
  - 在每个epoch进行验证和测试推理
  - 保存最佳模型
- **输出**: 
  - 训练好的模型文件（保存在 `artifacts/detection/gnn_training/<hash>/<dataset>/trained_models/`）
  - 训练日志和损失值
- **依赖**: `graph_preprocessing`

### 7. **`evaluation`** - 评估
- **位置**: `pidsmaker/detection/evaluation.py`
- **功能**: 
  - 使用最佳模型进行最终评估
  - 计算性能指标（precision, recall, F1, ADP score等）
  - 生成评估图表（PR曲线、分数分布等）
  - 保存评估结果
- **输出**: 
  - `results.pth` - 每个节点的预测结果
  - `stats_*.pth` - 聚合的评估指标
  - `scores_*.pkl` - 用于绘图的原始数据
  - 评估图表（PNG/SVG格式）
- **依赖**: `gnn_training`

### 8. **`tracing`** - 溯源（可选）
- **位置**: `pidsmaker/triage/tracing.py`
- **功能**: 
  - 基于评估结果进行攻击溯源
  - 构建溯源图
  - 分析攻击路径
- **输出**: 溯源图和报告
- **依赖**: `evaluation`
- **注意**: 这个任务通常是可选的，不是所有配置都会执行

## 任务依赖关系图

```
build_graphs (图构建 + 边增强)
    ↓
transformation (图转换)
    ↓
feat_training (Embedding训练)
    ↓
feat_inference (Embedding推理)
    ↓
graph_preprocessing (图预处理)
    ↓
gnn_training (GNN训练)
    ↓
evaluation (评估)
    ↓
tracing (溯源，可选)
```

## VeloxPlug1 的特殊之处

### 边增强功能（在 build_graphs 阶段）

veloxplug1 在 `build_graphs` 阶段增加了边增强功能：

```yaml
preprocessing:
  build_graphs:
    use_edge_augmentation: True
    edge_augmentation:
      llm_api_url: http://192.168.2.6:8000
      llm_model: Qwen/Qwen3-30B-A3B-Instruct-2507
      # ... 其他参数
```

**执行时机**: 在 `gen_edge_fused_tw()` 函数执行完成后，`perform_edge_augmentation()` 会被调用

**执行内容**:
1. 遍历每个day的图目录
2. 随机选择一个图文件
3. 从图中提取事件序列
4. 使用随机游走采样
5. 调用LLM API获取新的边关系
6. 将高置信度的新边添加到图中
7. 保存增强后的图

## 任务执行检查

每个任务完成后会在其任务路径下创建 `done.txt` 文件，用于：
- 标记任务已完成
- 决定是否需要重新执行（如果文件存在且配置未变，则跳过）

## 查看任务执行状态

运行时会输出每个任务的执行状态：
- ✅ 如果任务已完成且配置未变 → 跳过
- 🔄 如果任务需要执行 → 运行并显示进度

## 总结

VeloxPlug1 的完整运行流程包含 **8个子任务**，按顺序执行：
1. `build_graphs` - 图构建（包含边增强）
2. `transformation` - 图转换
3. `feat_training` - Embedding训练
4. `feat_inference` - Embedding推理
5. `graph_preprocessing` - 图预处理
6. `gnn_training` - GNN训练
7. `evaluation` - 评估
8. `tracing` - 溯源（可选）

每个任务都有明确的输入输出和依赖关系，系统会自动管理任务间的依赖和缓存机制。

