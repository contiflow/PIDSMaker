#!/usr/bin/env python3
"""
脚本用于加载和查看图文件信息
支持两种格式：
1. .simple 文件（CollatableTemporalData）
2. NetworkX 图文件（无扩展名）
"""

import os
import torch
from pathlib import Path
from collections import Counter
import numpy as np

try:
    import networkx as nx
    HAS_NETWORKX = True
except ImportError:
    HAS_NETWORKX = False
    print("警告: 未安装 networkx，无法查看 NetworkX 图文件")


def load_graph(filepath):
    """加载单个图文件，自动检测类型"""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"文件不存在: {filepath}")
    
    data = torch.load(filepath, map_location='cpu')
    return data


def detect_graph_type(data):
    """检测图的类型"""
    # 检查是否是 NetworkX 图
    if HAS_NETWORKX and isinstance(data, (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph)):
        return 'networkx'
    
    # 检查是否是 CollatableTemporalData 或 TemporalData
    if hasattr(data, 'src') and hasattr(data, 'dst') and hasattr(data, 't'):
        return 'temporal_data'
    
    # 检查是否是 PyG Data 对象
    if hasattr(data, '_store') and hasattr(data, 'edge_index'):
        return 'pyg_data'
    
    # 默认返回未知类型
    return 'unknown'


def analyze_graph(data, filepath=None):
    """分析图的基本信息"""
    
    # 基本信息
    num_edges = len(data.src)
    num_nodes = len(torch.cat([data.src, data.dst]).unique())
    
    print(f"\n【图的基本信息】")
    print(f"  边数 (edges): {num_edges:,}")
    print(f"  节点数 (nodes): {num_nodes:,}")
    
    # 时间信息
    if hasattr(data, 't') and data.t is not None:
        t_min = data.t.min().item()
        t_max = data.t.max().item()
        t_span = t_max - t_min
        print(f"\n【时间信息】")
        print(f"  最早时间戳: {t_min}")
        print(f"  最晚时间戳: {t_max}")
        print(f"  时间跨度: {t_span:,} 纳秒 ({t_span/1e9:.2f} 秒)")
    
    # 节点类型信息
    if hasattr(data, 'node_type_src') and hasattr(data, 'node_type_dst'):
        src_types = data.node_type_src.max(dim=1).indices
        dst_types = data.node_type_dst.max(dim=1).indices
        all_types = torch.cat([src_types, dst_types])
        type_counts = Counter(all_types.tolist())
        print(f"\n【节点类型分布】")
        for node_type, count in sorted(type_counts.items()):
            print(f"  类型 {node_type}: {count:,} 次出现")
    
    # 边类型信息
    if hasattr(data, 'edge_type') and data.edge_type is not None:
        edge_types = data.edge_type.max(dim=1).indices
        edge_type_counts = Counter(edge_types.tolist())
        print(f"\n【边类型分布】")
        for edge_type, count in sorted(edge_type_counts.items()):
            print(f"  类型 {edge_type}: {count:,} 条边")
    
    # 消息向量信息
    if hasattr(data, 'msg') and data.msg is not None:
        print(f"\n【消息向量 (msg)】")
        print(f"  形状: {data.msg.shape}")
        print(f"  数据类型: {data.msg.dtype}")
        if len(data.msg.shape) == 2:
            print(f"  特征维度: {data.msg.shape[1]}")
    
    # 节点特征信息
    if hasattr(data, 'x_src') and data.x_src is not None:
        print(f"\n【源节点特征 (x_src)】")
        print(f"  形状: {data.x_src.shape}")
    if hasattr(data, 'x_dst') and data.x_dst is not None:
        print(f"\n【目标节点特征 (x_dst)】")
        print(f"  形状: {data.x_dst.shape}")
    
    # 边特征信息
    if hasattr(data, 'edge_feats') and data.edge_feats is not None:
        print(f"\n【边特征 (edge_feats)】")
        print(f"  形状: {data.edge_feats.shape}")
    
    # 标签信息
    if hasattr(data, 'y') and data.y is not None:
        y_counts = Counter(data.y.tolist())
        print(f"\n【标签分布】")
        for label, count in sorted(y_counts.items()):
            print(f"  标签 {label}: {count:,} 条边")
    
    # 节点度统计
    if hasattr(data, 'src') and hasattr(data, 'dst'):
        all_nodes = torch.cat([data.src, data.dst])
        node_counts = Counter(all_nodes.tolist())
        degrees = list(node_counts.values())
        if degrees:
            print(f"\n【节点度统计】")
            print(f"  平均度: {np.mean(degrees):.2f}")
            print(f"  最大度: {max(degrees)}")
            print(f"  最小度: {min(degrees)}")
            print(f"  中位数度: {np.median(degrees):.2f}")
    
    # 显示所有属性
    print(f"\n【所有可用属性】")
    for key in data._store.keys():
        value = getattr(data, key)
        if isinstance(value, torch.Tensor):
            print(f"  {key}: {value.shape} ({value.dtype})")
        else:
            print(f"  {key}: {type(value).__name__}")
    
    print("\n")


def analyze_networkx_graph(graph, filepath=None):
    """分析 NetworkX 图的基本信息"""
    
    # 基本信息
    num_nodes = graph.number_of_nodes()
    num_edges = graph.number_of_edges()
    
    print(f"\n【图的基本信息】")
    print(f"  节点数 (nodes): {num_nodes:,}")
    print(f"  边数 (edges): {num_edges:,}")
    print(f"  图类型: {type(graph).__name__}")
    print(f"  是否有向: {graph.is_directed()}")
    print(f"  是否多重图: {graph.is_multigraph()}")
    
    # 节点属性信息
    node_attrs = []
    if num_nodes > 0:
        sample_node = list(graph.nodes())[0]
        node_attrs = list(graph.nodes[sample_node].keys()) if graph.nodes[sample_node] else []
        if node_attrs:
            print(f"\n【节点属性】")
            print(f"  节点属性: {node_attrs}")
            # 显示节点属性示例
            print(f"  示例节点 {sample_node} 的属性:")
            for attr in node_attrs[:5]:  # 只显示前5个属性
                value = graph.nodes[sample_node].get(attr)
                if isinstance(value, (int, float, str)):
                    print(f"    {attr}: {value}")
                else:
                    print(f"    {attr}: {type(value).__name__}")
    
    # 边属性信息
    edge_attrs = []
    if num_edges > 0:
        # 对于多重图，边是 (u, v, k) 三元组；对于普通图，边是 (u, v) 二元组
        if graph.is_multigraph():
            sample_edge = list(graph.edges(keys=True))[0]  # 返回 (u, v, k)
            sample_edge_key = sample_edge  # (u, v, k)
            sample_edge_display = (sample_edge[0], sample_edge[1])  # (u, v) 用于显示
        else:
            sample_edge = list(graph.edges())[0]  # 返回 (u, v)
            sample_edge_key = sample_edge
            sample_edge_display = sample_edge
        
        # 获取边属性
        if graph.is_multigraph():
            edge_attrs = list(graph.edges[sample_edge_key].keys()) if graph.edges[sample_edge_key] else []
        else:
            edge_attrs = list(graph.edges[sample_edge_key].keys()) if graph.edges[sample_edge_key] else []
        
        if edge_attrs:
            print(f"\n【边属性】")
            print(f"  边属性: {edge_attrs}")
            # 显示边属性示例
            if graph.is_multigraph():
                print(f"  示例边 {sample_edge_display} (key={sample_edge_key[2]}) 的属性:")
            else:
                print(f"  示例边 {sample_edge_display} 的属性:")
            for attr in edge_attrs[:5]:  # 只显示前5个属性
                value = graph.edges[sample_edge_key].get(attr)
                if isinstance(value, (int, float, str)):
                    print(f"    {attr}: {value}")
                else:
                    print(f"    {attr}: {type(value).__name__}")
    
    # 节点类型统计（如果有 type 属性）
    if num_nodes > 0 and node_attrs and 'type' in node_attrs:
        node_types = [graph.nodes[n].get('type') for n in graph.nodes()]
        type_counts = Counter([t for t in node_types if t is not None])
        if type_counts:
            print(f"\n【节点类型分布】")
            for node_type, count in sorted(type_counts.items()):
                print(f"  类型 {node_type}: {count:,} 个节点")
    
    # 边类型统计（如果有 type 或 label 属性）
    if num_edges > 0 and edge_attrs:
        edge_type_attr = None
        for attr in ['type', 'label']:
            if attr in edge_attrs:
                edge_type_attr = attr
                break
        
        if edge_type_attr:
            # 对于多重图，需要包含键
            if graph.is_multigraph():
                edge_types = [graph.edges[e].get(edge_type_attr) for e in graph.edges(keys=True)]
            else:
                edge_types = [graph.edges[e].get(edge_type_attr) for e in graph.edges()]
            type_counts = Counter([t for t in edge_types if t is not None])
            if type_counts:
                print(f"\n【边类型分布】")
                for edge_type, count in sorted(type_counts.items()):
                    print(f"  类型 {edge_type}: {count:,} 条边")
    
    # 时间信息（如果有 time 属性）
    if num_edges > 0 and edge_attrs and 'time' in edge_attrs:
        # 对于多重图，需要包含键
        if graph.is_multigraph():
            times = [graph.edges[e].get('time') for e in graph.edges(keys=True)]
        else:
            times = [graph.edges[e].get('time') for e in graph.edges()]
        times = [t for t in times if t is not None]
        if times:
            t_min = min(times)
            t_max = max(times)
            t_span = t_max - t_min
            print(f"\n【时间信息】")
            print(f"  最早时间戳: {t_min}")
            print(f"  最晚时间戳: {t_max}")
            print(f"  时间跨度: {t_span:,} 纳秒 ({t_span/1e9:.2f} 秒)")
    
    # 标签信息（如果有 y 属性）
    if num_edges > 0 and edge_attrs and 'y' in edge_attrs:
        # 对于多重图，需要包含键
        if graph.is_multigraph():
            labels = [graph.edges[e].get('y') for e in graph.edges(keys=True)]
        else:
            labels = [graph.edges[e].get('y') for e in graph.edges()]
        label_counts = Counter([l for l in labels if l is not None])
        if label_counts:
            print(f"\n【标签分布】")
            for label, count in sorted(label_counts.items()):
                print(f"  标签 {label}: {count:,} 条边")
    
    # 节点度统计
    if num_nodes > 0:
        degrees = [graph.degree(n) for n in graph.nodes()]
        if degrees:
            print(f"\n【节点度统计】")
            print(f"  平均度: {np.mean(degrees):.2f}")
            print(f"  最大度: {max(degrees)}")
            print(f"  最小度: {min(degrees)}")
            print(f"  中位数度: {np.median(degrees):.2f}")
    
    # 连通性信息
    if not graph.is_directed():
        num_components = nx.number_connected_components(graph)
        print(f"\n【连通性】")
        print(f"  连通分量数: {num_components}")
    else:
        num_weakly_connected = nx.number_weakly_connected_components(graph)
        num_strongly_connected = nx.number_strongly_connected_components(graph)
        print(f"\n【连通性】")
        print(f"  弱连通分量数: {num_weakly_connected}")
        print(f"  强连通分量数: {num_strongly_connected}")
    
    # 显示前几条边
    print(f"\n【前5条边】")
    if graph.is_multigraph():
        edges_list = list(graph.edges(keys=True, data=True))[:5]
        for i, (u, v, k, attrs) in enumerate(edges_list):
            attrs_str = ", ".join([f"{key}={val}" for key, val in list(attrs.items())[:3]])
            print(f"  边 {i}: {u} -> {v} (key={k})" + (f" ({attrs_str})" if attrs_str else ""))
    else:
        edges_list = list(graph.edges(data=True))[:5]
        for i, (u, v, attrs) in enumerate(edges_list):
            attrs_str = ", ".join([f"{k}={v}" for k, v in list(attrs.items())[:3]])
            print(f"  边 {i}: {u} -> {v}" + (f" ({attrs_str})" if attrs_str else ""))
    
    print("\n")


def inspect_directory(directory, max_files=5):
    """检查目录中的所有图文件"""
    directory = Path(directory)
    
    # 查找所有图文件：.simple 文件和无扩展名的文件（可能是 NetworkX 图）
    simple_files = list(directory.rglob("*.simple"))
    # 查找无扩展名的文件（可能是 NetworkX 图）
    nx_files = [f for f in directory.rglob("*") 
                if f.is_file() and not f.suffix and f.name != ".gitkeep"]
    
    all_files = simple_files + nx_files
    
    if not all_files:
        print(f"在 {directory} 中未找到图文件")
        return
    
    print(f"找到 {len(all_files)} 个图文件 ({len(simple_files)} 个 .simple 文件, {len(nx_files)} 个其他文件)\n")
    
    # 分析前几个文件
    for i, filepath in enumerate(sorted(all_files)[:max_files]):
        try:
            data = load_graph(str(filepath))
            graph_type = detect_graph_type(data)
            
            print("=" * 80)
            print(f"文件 #{i+1}: {os.path.basename(filepath)}")
            print(f"文件类型: {graph_type}")
            print("=" * 80)
            
            if graph_type == 'networkx':
                analyze_networkx_graph(data, str(filepath))
            elif graph_type == 'temporal_data':
                analyze_graph(data, str(filepath))
            else:
                print(f"未知的图类型，尝试通用分析...")
                print(f"对象类型: {type(data).__name__}")
                if hasattr(data, '__dict__'):
                    print(f"属性: {list(vars(data).keys())}")
            
        except Exception as e:
            print(f"加载文件 #{i+1}: {filepath} 时出错: {e}\n")
            import traceback
            traceback.print_exc()
    
    if len(all_files) > max_files:
        print(f"... (还有 {len(all_files) - max_files} 个文件未显示)")


def compare_graphs(filepaths):
    """比较多个图文件"""
    print("=" * 80)
    print("【图文件对比】")
    print("=" * 80)
    
    results = []
    for filepath in filepaths:
        try:
            data = load_graph(filepath)
            num_edges = len(data.src)
            num_nodes = len(torch.cat([data.src, data.dst]).unique())
            t_min = data.t.min().item() if hasattr(data, 't') else None
            t_max = data.t.max().item() if hasattr(data, 't') else None
            
            results.append({
                'file': os.path.basename(filepath),
                'edges': num_edges,
                'nodes': num_nodes,
                't_min': t_min,
                't_max': t_max,
            })
        except Exception as e:
            print(f"加载 {filepath} 失败: {e}")
    
    # 打印对比表格
    print(f"\n{'文件名':<60} {'边数':<12} {'节点数':<12} {'时间范围':<30}")
    print("-" * 120)
    for r in results:
        time_range = f"{r['t_min']}~{r['t_max']}" if r['t_min'] else "N/A"
        print(f"{r['file']:<60} {r['edges']:<12,} {r['nodes']:<12,} {time_range:<30}")


if __name__ == "__main__":
    import sys
    
    # 示例用法
    if len(sys.argv) > 1:
        path = sys.argv[1]
        if os.path.isfile(path):
            # 单个文件
            data = load_graph(path)
            graph_type = detect_graph_type(data)
            
            print("=" * 80)
            print(f"文件: {os.path.basename(path)}")
            print(f"文件类型: {graph_type}")
            print("=" * 80)
            
            if graph_type == 'networkx':
                analyze_networkx_graph(data, path)
            elif graph_type == 'temporal_data':
                analyze_graph(data, path)
            else:
                print(f"未知的图类型: {type(data).__name__}")
                if hasattr(data, '__dict__'):
                    print(f"属性: {list(vars(data).keys())}")
        elif os.path.isdir(path):
            # 目录
            max_files = int(sys.argv[2]) if len(sys.argv) > 2 else 5
            inspect_directory(path, max_files)
        else:
            print(f"路径不存在: {path}")
    else:
        # 默认示例：使用用户提供的路径
        default_path = "artifacts/featurization/CADETS_E3/feat_inference/ba0e505eaac1b28b6f3253a9e7b11694b5bc3846fe75f0f42a16f457b82cb8fe/edge_embeds/train"
        
        print("使用方法:")
        print("  python inspect_graphs.py <文件路径>           # 查看单个文件")
        print("  python inspect_graphs.py <目录路径> [数量]     # 查看目录中的文件")
        print(f"\n支持的文件类型:")
        print("  - .simple 文件 (CollatableTemporalData)")
        print("  - NetworkX 图文件 (无扩展名)")
        print(f"\n示例（使用默认路径）:")
        print(f"  python inspect_graphs.py {default_path}")
        print(f"\n正在使用默认路径查看前3个文件...\n")
        
        if os.path.exists(default_path):
            inspect_directory(default_path, max_files=3)
        else:
            print(f"默认路径不存在: {default_path}")
            print("请提供正确的文件或目录路径")

