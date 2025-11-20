# GNN模型训练参数位置说明

## 1. 配置文件位置

GNN训练参数主要在 **YAML配置文件** 的 `detection.gnn_training` 部分定义。

### 主要配置文件示例：
- `config/orthrus.yml`
- `config/veloxplug1.yml`
- `config/kairos.yml`
- `config/magic.yml`
- `config/nodlink.yml`
- 等等...

### 配置结构示例：

```yaml
detection:
  gnn_training:
    used_method: default
    use_seed: True
    deterministic: False
    num_epochs: 12          # 训练轮数
    patience: 3              # Early stopping的耐心值
    lr: 0.00001             # 学习率
    weight_decay: 0.00001   # 权重衰减（L2正则化）
    node_hid_dim: 128       # 编码器隐藏层维度
    node_out_dim: 64        # 编码器输出维度
    grad_accumulation: 1    # 梯度累积步数
    encoder:
      dropout: 0.5          # Dropout率
      used_methods: tgn,graph_attention  # 使用的编码器方法
      graph_attention:
        activation: relu
        num_heads: 8
        concat: True
        flow: source_to_target
        num_layers: 2
      tgn:
        tgn_memory_dim: 100
        tgn_time_dim: 100
        use_node_feats_in_gnn: True
        use_memory: False
        use_time_order_encoding: False
        project_src_dst: True
    decoder:
      used_methods: predict_edge_type
      predict_edge_type:
        decoder: edge_mlp
        edge_mlp:
          architecture_str: linear(0.5) | relu
          src_dst_projection_coef: 2
```

## 2. 配置定义位置

参数的定义和验证规则在：
- **文件**: `pidsmaker/config/config.py`
- **位置**: `TASK_ARGS["detection"]["gnn_training"]` (约第747-796行)

这里定义了所有可用的训练参数及其类型、验证规则和描述。

## 3. 训练代码使用位置

训练参数在以下文件中被使用：

### 主要训练循环：
- **文件**: `pidsmaker/detection/training_methods/training_loop.py`
- **关键使用**:
  ```python
  num_epochs = cfg.detection.gnn_training.num_epochs
  patience = cfg.detection.gnn_training.patience
  grad_acc = cfg.detection.gnn_training.grad_accumulation
  ```

### 优化器创建：
- **文件**: `pidsmaker/factory.py`
- **函数**: `optimizer_factory()`
- **使用**: `lr`, `weight_decay` 等参数

### 模型构建：
- **文件**: `pidsmaker/factory.py`
- **函数**: `build_model()`
- **使用**: `node_hid_dim`, `node_out_dim`, `encoder.*`, `decoder.*` 等参数

## 4. 主要训练参数说明

### 基础训练参数：
- **`num_epochs`**: 训练的最大轮数
- **`patience`**: Early stopping的耐心值（验证集性能不提升的轮数）
- **`lr`**: 学习率（learning rate）
- **`weight_decay`**: L2正则化系数
- **`grad_accumulation`**: 梯度累积步数（用于模拟更大的batch size）

### 模型架构参数：
- **`node_hid_dim`**: 编码器隐藏层维度
- **`node_out_dim`**: 编码器输出层维度
- **`encoder.dropout`**: 编码器的Dropout率
- **`encoder.used_methods`**: 使用的编码器类型（如 `graph_attention`, `tgn`, `sum_aggregation` 等）

### 编码器特定参数：
根据选择的编码器方法，会有不同的子参数：
- **Graph Attention**: `num_heads`, `num_layers`, `activation`, `concat`, `flow`
- **TGN**: `tgn_memory_dim`, `tgn_time_dim`, `use_memory`, `use_time_order_encoding`
- **Magic GAT**: `num_layers`, `num_heads`, `negative_slope`, `alpha_l`

### 解码器参数：
- **`decoder.used_methods`**: 使用的解码器类型（如 `predict_edge_type`, `reconstruct_node_features` 等）
- 根据解码器类型有不同的子参数

## 5. 如何修改训练参数

### 方法1：直接修改YAML配置文件
编辑对应的配置文件（如 `config/veloxplug1.yml`），修改 `detection.gnn_training` 下的参数。

### 方法2：使用配置文件继承
如果使用 `_include_yml`，可以在子配置文件中覆盖父配置的参数：
```yaml
_include_yml: orthrus

detection:
  gnn_training:
    lr: 0.0001  # 覆盖父配置的学习率
    num_epochs: 20  # 覆盖父配置的轮数
```

## 6. 查看当前使用的参数

训练时，参数会被记录在：
- **日志文件**: `artifacts/detection/training/.../logs/`
- **WandB** (如果启用): 所有超参数会被记录

## 7. 相关文件列表

- 配置定义: `pidsmaker/config/config.py`
- 训练循环: `pidsmaker/detection/training_methods/training_loop.py`
- 模型构建: `pidsmaker/factory.py`
- 优化器创建: `pidsmaker/factory.py`
- 推理循环: `pidsmaker/detection/training_methods/inference_loop.py`

