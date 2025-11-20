#!/usr/bin/env python3
"""
简单的示例：如何加载和查看 .simple 图文件

使用方法：
1. 确保已安装 PyTorch: pip install torch
2. 运行: python example_load_graph.py
"""

import torch
import os
from collections import Counter


def load_and_inspect_graph(filepath):
    """加载并查看单个图文件"""
    
    # 1. 加载图文件
    print(f"正在加载: {filepath}")
    data = torch.load(filepath, map_location='cpu')
    print("✓ 加载成功！\n")
    
    # 2. 查看基本属性
    print("=" * 60)
    print("【图的基本信息】")
    print("=" * 60)
    
    # 边数
    num_edges = len(data.src)
    print(f"边数: {num_edges:,}")
    
    # 节点数（去重）
    all_nodes = torch.cat([data.src, data.dst])
    unique_nodes = all_nodes.unique()
    num_nodes = len(unique_nodes)
    print(f"节点数: {num_nodes:,}")
    
    # 时间信息
    if hasattr(data, 't') and data.t is not None:
        t_min = data.t.min().item()
        t_max = data.t.max().item()
        print(f"时间范围: {t_min} ~ {t_max}")
        print(f"时间跨度: {(t_max - t_min) / 1e9:.2f} 秒")
    
    # 3. 查看消息向量
    if hasattr(data, 'msg') and data.msg is not None:
        print(f"\n消息向量 (msg):")
        print(f"  形状: {data.msg.shape}")
        print(f"  前3条边的消息向量:")
        for i in range(min(3, len(data.msg))):
            print(f"    边 {i}: {data.msg[i][:5].tolist()}... (只显示前5维)")
    
    # 4. 查看节点类型
    if hasattr(data, 'node_type_src') and hasattr(data, 'node_type_dst'):
        src_types = data.node_type_src.max(dim=1).indices
        dst_types = data.node_type_dst.max(dim=1).indices
        all_types = torch.cat([src_types, dst_types])
        type_counts = Counter(all_types.tolist())
        print(f"\n节点类型分布:")
        for node_type, count in sorted(type_counts.items()):
            print(f"  类型 {node_type}: {count:,} 次")
    
    # 5. 查看边类型
    if hasattr(data, 'edge_type') and data.edge_type is not None:
        edge_types = data.edge_type.max(dim=1).indices
        edge_type_counts = Counter(edge_types.tolist())
        print(f"\n边类型分布:")
        for edge_type, count in sorted(edge_type_counts.items()):
            print(f"  类型 {edge_type}: {count:,} 条边")
    
    # 6. 查看前几条边
    print(f"\n前5条边:")
    for i in range(min(5, num_edges)):
        src = data.src[i].item()
        dst = data.dst[i].item()
        t = data.t[i].item() if hasattr(data, 't') else None
        print(f"  边 {i}: {src} -> {dst}" + (f" (时间: {t})" if t else ""))
    
    # 7. 查看所有可用属性
    print(f"\n所有可用属性:")
    for key in dir(data):
        if not key.startswith('_') and not callable(getattr(data, key)):
            value = getattr(data, key)
            if isinstance(value, torch.Tensor):
                print(f"  {key}: Tensor {list(value.shape)}")
            else:
                print(f"  {key}: {type(value).__name__}")
    
    return data


def load_multiple_graphs(directory, max_files=3):
    """加载目录中的多个图文件"""
    files = sorted([f for f in os.listdir(directory) if f.endswith('.simple')])
    
    print(f"找到 {len(files)} 个图文件，显示前 {max_files} 个:\n")
    
    for i, filename in enumerate(files[:max_files]):
        filepath = os.path.join(directory, filename)
        print(f"\n{'='*60}")
        print(f"文件 {i+1}/{min(max_files, len(files))}: {filename}")
        print(f"{'='*60}")
        
        try:
            data = load_and_inspect_graph(filepath)
        except Exception as e:
            print(f"错误: {e}")
        
        print("\n")


if __name__ == "__main__":
    # 示例路径
    example_file = "artifacts/featurization/CADETS_E3/feat_inference/ba0e505eaac1b28b6f3253a9e7b11694b5bc3846fe75f0f42a16f457b82cb8fe/edge_embeds/train/2018-04-02 18:07:41.923350864~2018-04-02 18:22:55.633330188.TemporalData.simple"
    
    example_dir = "artifacts/featurization/CADETS_E3/feat_inference/ba0e505eaac1b28b6f3253a9e7b11694b5bc3846fe75f0f42a16f457b82cb8fe/edge_embeds/train"
    
    print("=" * 60)
    print("图文件加载示例")
    print("=" * 60)
    print("\n选项 1: 加载单个文件")
    print("选项 2: 加载目录中的多个文件\n")
    
    # 尝试加载单个文件
    if os.path.exists(example_file):
        print("【示例 1: 加载单个文件】\n")
        load_and_inspect_graph(example_file)
    else:
        print(f"示例文件不存在: {example_file}\n")
    
    # 尝试加载目录
    if os.path.exists(example_dir):
        print("\n" + "="*60)
        print("【示例 2: 加载目录中的多个文件】\n")
        load_multiple_graphs(example_dir, max_files=2)
    else:
        print(f"示例目录不存在: {example_dir}\n")
    
    print("\n" + "="*60)
    print("使用说明:")
    print("="*60)
    print("""
# 加载单个文件
data = torch.load('path/to/file.TemporalData.simple', map_location='cpu')

# 访问图的属性
num_edges = len(data.src)                    # 边数
num_nodes = len(torch.cat([data.src, data.dst]).unique())  # 节点数
time_range = (data.t.min(), data.t.max())    # 时间范围

# 访问节点和边
src_nodes = data.src                          # 源节点列表
dst_nodes = data.dst                          # 目标节点列表
edge_types = data.edge_type                   # 边类型
node_types_src = data.node_type_src           # 源节点类型
node_types_dst = data.node_type_dst           # 目标节点类型
messages = data.msg                           # 消息向量

# 遍历所有边
for i in range(len(data.src)):
    src = data.src[i].item()
    dst = data.dst[i].item()
    t = data.t[i].item()
    print(f"边 {i}: {src} -> {dst} at time {t}")
    """)

