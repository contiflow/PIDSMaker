#!/usr/bin/env python3
"""
PyTorch 中查找一维 tensor 中等于某个固定值的索引的示例
"""

import torch

# 创建一个示例 tensor
tensor = torch.tensor([1, 2, 3, 2, 4, 2, 5])
target_value = 2

print("原始 tensor:", tensor)
print("目标值:", target_value)
print("\n" + "=" * 60)

# 方法 1: 使用 == 和 nonzero() (推荐)
print("\n【方法 1: 使用 == 和 nonzero()】")
indices = (tensor == target_value).nonzero(as_tuple=False).squeeze()
print(f"索引: {indices}")
print(f"类型: {type(indices)}")
print(f"形状: {indices.shape}")

# 如果只有一个匹配，squeeze() 会返回标量，可以用 flatten() 或保持维度
indices_flat = (tensor == target_value).nonzero(as_tuple=False).flatten()
print(f"使用 flatten(): {indices_flat}")

# 方法 2: 使用 == 和 where()
print("\n【方法 2: 使用 == 和 where()】")
indices = torch.where(tensor == target_value)[0]
print(f"索引: {indices}")
print(f"类型: {type(indices)}")

# 方法 3: 使用 torch.eq() 和 nonzero()
print("\n【方法 3: 使用 torch.eq() 和 nonzero()】")
indices = torch.eq(tensor, target_value).nonzero(as_tuple=False).squeeze()
print(f"索引: {indices}")

# 方法 4: 使用布尔索引（直接获取值，不是索引）
print("\n【方法 4: 使用布尔索引（获取值）】")
values = tensor[tensor == target_value]
print(f"匹配的值: {values}")
print("注意：这个方法返回的是值，不是索引")

# 方法 5: 使用 argwhere() (等价于 nonzero())
print("\n【方法 5: 使用 argwhere()】")
indices = (tensor == target_value).argwhere().squeeze()
print(f"索引: {indices}")

# 方法 6: 如果需要多个值
print("\n【方法 6: 查找多个值】")
target_values = torch.tensor([2, 4])
# 方法 6a: 使用 isin()
mask = torch.isin(tensor, target_values)
indices = mask.nonzero(as_tuple=False).squeeze()
print(f"值 {target_values.tolist()} 的索引: {indices}")

# 方法 6b: 使用循环
print("\n【方法 6b: 分别查找每个值】")
for val in target_values:
    idx = (tensor == val).nonzero(as_tuple=False).squeeze()
    print(f"值 {val.item()} 的索引: {idx}")

# 实际应用示例
print("\n" + "=" * 60)
print("【实际应用示例】")
print("=" * 60)

# 示例 1: 在图数据中查找特定节点的所有边
print("\n示例 1: 在图数据中查找特定节点的所有边")
src_nodes = torch.tensor([0, 1, 2, 1, 3, 1, 4])
target_node = 1

# 查找该节点作为源节点的所有边的索引
edge_indices = (src_nodes == target_node).nonzero(as_tuple=False).squeeze()
print(f"节点 {target_node} 作为源节点的边索引: {edge_indices}")
print(f"对应的目标节点: {src_nodes[edge_indices]}")

# 示例 2: 查找特定时间范围的边
print("\n示例 2: 查找特定时间范围的边")
timestamps = torch.tensor([100, 200, 150, 300, 250, 180, 400])
time_start, time_end = 150, 300

# 查找时间在范围内的边的索引
time_mask = (timestamps >= time_start) & (timestamps <= time_end)
time_indices = time_mask.nonzero(as_tuple=False).squeeze()
print(f"时间范围 [{time_start}, {time_end}] 内的边索引: {time_indices}")
print(f"对应的时间戳: {timestamps[time_indices]}")

# 示例 3: 查找特定边类型的边
print("\n示例 3: 查找特定边类型的边")
edge_types = torch.tensor([0, 1, 2, 1, 0, 1, 2])
target_edge_type = 1

edge_type_indices = (edge_types == target_edge_type).nonzero(as_tuple=False).squeeze()
print(f"边类型 {target_edge_type} 的边索引: {edge_type_indices}")

# 示例 4: 处理空结果的情况
print("\n示例 4: 处理空结果的情况")
target_value_not_found = 99
indices = (tensor == target_value_not_found).nonzero(as_tuple=False)
if len(indices) > 0:
    indices = indices.squeeze()
    print(f"找到索引: {indices}")
else:
    print(f"未找到值 {target_value_not_found}")

# 示例 5: 获取第一个匹配的索引
print("\n示例 5: 获取第一个匹配的索引")
first_index = (tensor == target_value).nonzero(as_tuple=False)
if len(first_index) > 0:
    first_index = first_index[0].item()
    print(f"第一个匹配的索引: {first_index}")
else:
    print("未找到匹配")

# 示例 6: 获取最后一个匹配的索引
print("\n示例 6: 获取最后一个匹配的索引")
all_indices = (tensor == target_value).nonzero(as_tuple=False)
if len(all_indices) > 0:
    last_index = all_indices[-1].item()
    print(f"最后一个匹配的索引: {last_index}")
else:
    print("未找到匹配")

print("\n" + "=" * 60)
print("【总结】")
print("=" * 60)
print("""
最常用的方法：
1. (tensor == value).nonzero(as_tuple=False).squeeze()  # 推荐
2. torch.where(tensor == value)[0]                      # 简洁
3. torch.eq(tensor, value).nonzero(as_tuple=False).squeeze()

注意事项：
- 如果只有一个匹配，squeeze() 可能返回标量（0维tensor）
- 如果可能有多个匹配，使用 flatten() 或保持维度
- 如果可能没有匹配，需要检查结果是否为空
- 使用 as_tuple=False 返回 2D tensor，使用 as_tuple=True 返回元组
""")

