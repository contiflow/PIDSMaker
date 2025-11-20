# Velox配置（Encoder为None）可调整的超参数

当 `encoder.used_methods: none`（只有linear layer）时，仍然有很多超参数可以调整：

## 1. 训练超参数（gnn_training级别）

```yaml
detection:
  gnn_training:
    num_epochs: 12          # 训练轮数
    patience: 3             # Early stopping耐心值
    lr: 0.0001             # 学习率 ⭐ 重要
    weight_decay: 0.00001   # L2正则化系数 ⭐ 重要
    node_hid_dim: 128       # 隐藏层维度（linear layer的中间层）
    node_out_dim: 64        # 输出维度（linear layer的输出层）⭐ 重要
    grad_accumulation: 1    # 梯度累积步数
    use_seed: True          # 是否使用随机种子
    deterministic: False    # 是否使用确定性算法
```

**推荐调整范围**：
- `lr`: [0.00001, 0.001] - 学习率对性能影响很大
- `weight_decay`: [0.00001, 0.001] - 正则化强度
- `node_hid_dim`: [64, 256] - 隐藏层维度
- `node_out_dim`: [32, 256] - 输出维度，通常设为 `node_hid_dim` 的 0.5-1.0 倍
- `num_epochs`: [10, 50] - 根据数据集大小调整
- `patience`: [3, 10] - Early stopping

## 2. Encoder参数（即使只有linear）

```yaml
detection:
  gnn_training:
    encoder:
      used_methods: none
      dropout: 0.3          # Dropout率 ⭐ 重要
      x_is_tuple: True      # 是否区分source和destination节点
```

**推荐调整范围**：
- `dropout`: [0.0, 0.5] - 防止过拟合，通常0.2-0.4效果较好
- `x_is_tuple`: True/False - 对于边预测任务，True通常更好

## 3. Decoder参数（predict_edge_type + edge_mlp）

```yaml
detection:
  gnn_training:
    decoder:
      used_methods: predict_edge_type
      predict_edge_type:
        decoder: edge_mlp
        use_triplet_types: False
        balanced_loss: False      # 是否使用平衡损失
        naturalness_loss: False   # 是否使用自然度损失 ⭐ 可尝试
        edge_mlp:
          architecture_str: linear(0.5) | relu  # MLP架构 ⭐ 重要
          src_dst_projection_coef: 2            # 投影系数 ⭐ 重要
```

### 3.1 architecture_str 详解

`architecture_str` 定义decoder的MLP结构：
- `linear(x)`: 线性层，x是输入维度的倍数
- `relu`, `leaky_relu`, `tanh`: 激活函数
- `|`: 连接符

**示例**：
```yaml
# 简单：单层 + ReLU
architecture_str: linear(0.5) | relu
# 输入128 → Linear(128, 64) → ReLU → Linear(64, num_edge_types)

# 更深：两层 + ReLU
architecture_str: linear(2) | relu | linear(0.5) | relu
# 输入128 → Linear(128, 256) → ReLU → Linear(256, 128) → ReLU → Linear(128, num_edge_types)

# 更宽：更大的中间层
architecture_str: linear(4) | relu
# 输入128 → Linear(128, 512) → ReLU → Linear(512, num_edge_types)
```

**推荐调整**：
- `linear(0.5) | relu` - 默认，压缩到一半
- `linear(1.0) | relu` - 保持相同维度
- `linear(2) | relu` - 扩展到2倍
- `linear(2) | relu | linear(0.5) | relu` - 两层网络

### 3.2 src_dst_projection_coef

控制source和destination节点投影的维度：
- `src_dst_projection_coef: 1` - 投影到相同维度
- `src_dst_projection_coef: 2` - 投影到2倍维度（默认，通常更好）

**推荐调整范围**: [1, 4]

### 3.3 Loss函数选项

```yaml
predict_edge_type:
  balanced_loss: True      # 使用类别平衡损失（处理类别不平衡）
  naturalness_loss: True   # 使用自然度损失（基于LLM的权重）
  use_triplet_types: False # 是否使用三元组类型
```

**注意**：`balanced_loss` 和 `naturalness_loss` 只能选一个！

## 4. 图预处理参数（graph_preprocessing）

```yaml
detection:
  graph_preprocessing:
    intra_graph_batching:
      used_methods: edges
      edges:
        intra_graph_batch_size: 1024  # Batch size ⭐ 可调整
```

**推荐调整范围**：
- `intra_graph_batch_size`: [512, 2048] - 根据GPU内存调整

## 5. 完整配置示例

```yaml
detection:
  graph_preprocessing:
    intra_graph_batching:
      used_methods: edges
      edges:
        intra_graph_batch_size: 1024  # 可调整
  
  gnn_training:
    # 训练超参数
    num_epochs: 20           # 增加训练轮数
    patience: 5              # 增加耐心值
    lr: 0.0005               # 尝试更大的学习率
    weight_decay: 0.0001     # 增加正则化
    node_hid_dim: 256        # 增加隐藏层维度
    node_out_dim: 128        # 增加输出维度
    grad_accumulation: 2     # 梯度累积
    
    encoder:
      used_methods: none
      dropout: 0.4           # 增加dropout
      x_is_tuple: True
    
    decoder:
      used_methods: predict_edge_type
      predict_edge_type:
        decoder: edge_mlp
        use_triplet_types: False
        naturalness_loss: True  # 尝试自然度损失
        edge_mlp:
          architecture_str: linear(2) | relu | linear(0.5) | relu  # 更深的网络
          src_dst_projection_coef: 3  # 更大的投影系数
```

## 6. 超参数调优建议

### 优先级1（最重要）：
1. **`lr`** - 学习率，影响最大
2. **`node_out_dim`** - 输出维度，影响模型容量
3. **`decoder.predict_edge_type.edge_mlp.architecture_str`** - Decoder架构

### 优先级2（次重要）：
4. **`weight_decay`** - 正则化
5. **`encoder.dropout`** - Dropout率
6. **`node_hid_dim`** - 隐藏层维度

### 优先级3（可尝试）：
7. **`decoder.predict_edge_type.naturalness_loss`** - 自然度损失
8. **`decoder.predict_edge_type.edge_mlp.src_dst_projection_coef`** - 投影系数
9. **`num_epochs`** 和 **`patience`** - 训练策略

## 7. 参考配置

查看其他系统的配置作为参考：
- `config/orthrus.yml` - 使用TGN+GraphAttention
- `config/nodlink.yml` - 使用sum_aggregation
- `config/experiments/tuning/systems/cadets_e3/tuning_orthrus.yml` - 调优示例

## 8. 注意事项

1. **不会重新构建图**：修改这些参数不会触发图构建和embedding生成的重新执行
2. **快速实验**：可以快速调整这些参数进行实验
3. **参数组合**：某些参数组合可能不兼容，注意检查错误信息
4. **资源消耗**：增加 `node_hid_dim`、`node_out_dim` 和更深的 `architecture_str` 会增加内存和计算量

