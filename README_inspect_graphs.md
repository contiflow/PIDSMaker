# 如何加载和查看图文件

本指南介绍如何使用 Python 加载和查看 `.simple` 图文件。

## 前置要求

```bash
pip install torch
```

## 快速开始

### 方法 1: 使用提供的脚本

```bash
# 查看单个文件
python inspect_graphs.py <文件路径>

# 查看目录中的文件（默认显示前5个）
python inspect_graphs.py <目录路径> [数量]

# 示例
python inspect_graphs.py artifacts/featurization/CADETS_E3/feat_inference/.../edge_embeds/train 3
```

### 方法 2: 使用简单示例脚本

```bash
python example_load_graph.py
```

### 方法 3: 在 Python 代码中直接使用

```python
import torch
from collections import Counter

# 1. 加载图文件
filepath = "path/to/file.TemporalData.simple"
data = torch.load(filepath, map_location='cpu')

# 2. 查看基本信息
print(f"边数: {len(data.src)}")
print(f"节点数: {len(torch.cat([data.src, data.dst]).unique())}")

# 3. 访问图的属性
src_nodes = data.src              # 源节点 (torch.Tensor)
dst_nodes = data.dst              # 目标节点 (torch.Tensor)
timestamps = data.t               # 时间戳 (torch.Tensor)
messages = data.msg               # 消息向量 (torch.Tensor)
edge_types = data.edge_type       # 边类型 (torch.Tensor)
node_types_src = data.node_type_src  # 源节点类型
node_types_dst = data.node_type_dst  # 目标节点类型

# 4. 遍历所有边
for i in range(len(data.src)):
    src = data.src[i].item()
    dst = data.dst[i].item()
    t = data.t[i].item()
    print(f"边 {i}: {src} -> {dst} at time {t}")

# 5. 统计节点类型
if hasattr(data, 'node_type_src'):
    src_types = data.node_type_src.max(dim=1).indices
    dst_types = data.node_type_dst.max(dim=1).indices
    all_types = torch.cat([src_types, dst_types])
    type_counts = Counter(all_types.tolist())
    print("节点类型分布:", type_counts)

# 6. 统计边类型
if hasattr(data, 'edge_type'):
    edge_types = data.edge_type.max(dim=1).indices
    edge_type_counts = Counter(edge_types.tolist())
    print("边类型分布:", edge_type_counts)
```

## 数据结构说明

每个 `.simple` 文件包含一个 `CollatableTemporalData` 对象，主要属性包括：

- **`src`**: 源节点索引 (torch.Tensor, shape: [num_edges])
- **`dst`**: 目标节点索引 (torch.Tensor, shape: [num_edges])
- **`t`**: 时间戳 (torch.Tensor, shape: [num_edges])
- **`msg`**: 消息向量 (torch.Tensor, shape: [num_edges, msg_dim])
  - 包含：源节点类型、源节点嵌入、边类型、目标节点类型、目标节点嵌入
- **`edge_type`**: 边类型 one-hot 编码 (torch.Tensor, shape: [num_edges, num_edge_types])
- **`node_type_src`**: 源节点类型 one-hot 编码 (torch.Tensor, shape: [num_edges, num_node_types])
- **`node_type_dst`**: 目标节点类型 one-hot 编码 (torch.Tensor, shape: [num_edges, num_node_types])
- **`y`**: 标签（如果存在）(torch.Tensor, shape: [num_edges])

## 常见操作

### 加载多个图文件

```python
import os
import torch

directory = "path/to/directory"
graph_files = sorted([f for f in os.listdir(directory) if f.endswith('.simple')])

graphs = []
for filename in graph_files:
    filepath = os.path.join(directory, filename)
    data = torch.load(filepath, map_location='cpu')
    graphs.append(data)
    print(f"加载 {filename}: {len(data.src)} 条边")
```

### 合并多个图

```python
from pidsmaker.utils.data_utils import collate_temporal_data

# 假设 graphs 是一个包含多个 CollatableTemporalData 的列表
combined_graph = collate_temporal_data(graphs)
```

### 筛选特定时间范围的边

```python
# 筛选时间在 [t_start, t_end] 范围内的边
t_start = 1522692461923350864
t_end = 1522693975633330188

mask = (data.t >= t_start) & (data.t <= t_end)
filtered_src = data.src[mask]
filtered_dst = data.dst[mask]
filtered_t = data.t[mask]
```

### 查找特定节点的所有邻居

```python
node_id = 123

# 查找该节点作为源节点的所有边
out_edges = data.src == node_id
out_neighbors = data.dst[out_edges]

# 查找该节点作为目标节点的所有边
in_edges = data.dst == node_id
in_neighbors = data.src[in_edges]

print(f"节点 {node_id} 的出度: {len(out_neighbors)}")
print(f"节点 {node_id} 的入度: {len(in_neighbors)}")
```

## 注意事项

1. **内存管理**: 加载大文件时使用 `map_location='cpu'` 避免 GPU 内存问题
2. **数据类型**: 节点类型和边类型通常是 one-hot 编码，需要使用 `.max(dim=1).indices` 获取实际类型
3. **时间戳**: 时间戳通常是纳秒级别的整数
4. **文件顺序**: 文件按时间窗口排序，文件名包含时间范围信息

## 故障排除

如果遇到 `ModuleNotFoundError: No module named 'torch'`:
```bash
pip install torch
```

如果文件加载失败，检查：
- 文件路径是否正确
- 文件是否完整（未损坏）
- PyTorch 版本是否兼容

