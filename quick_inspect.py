#!/usr/bin/env python3
"""
快速查看图文件的简单脚本
"""

import torch
import sys
import os

if len(sys.argv) < 2:
    print("使用方法: python quick_inspect.py <文件路径>")
    print("\n示例:")
    print("  python quick_inspect.py 'artifacts/featurization/.../edge_embeds/train/2018-04-02 18:07:41.923350864~2018-04-02 18:22:55.633330188.TemporalData.simple'")
    sys.exit(1)

filepath = sys.argv[1]

if not os.path.exists(filepath):
    print(f"错误: 文件不存在: {filepath}")
    sys.exit(1)

print(f"加载文件: {os.path.basename(filepath)}\n")

# 加载文件
data = torch.load(filepath, map_location='cpu')

# 基本信息
num_edges = len(data.src)
all_nodes = torch.cat([data.src, data.dst])
num_nodes = len(all_nodes.unique())

print("=" * 60)
print("基本信息")
print("=" * 60)
print(f"边数: {num_edges:,}")
print(f"节点数: {num_nodes:,}")

if hasattr(data, 't') and data.t is not None:
    t_min = data.t.min().item()
    t_max = data.t.max().item()
    print(f"时间范围: {t_min} ~ {t_max}")
    print(f"时间跨度: {(t_max - t_min) / 1e9:.2f} 秒")

# 查看属性
print("\n" + "=" * 60)
print("可用属性")
print("=" * 60)
for key in sorted(data._store.keys()):
    value = getattr(data, key)
    if isinstance(value, torch.Tensor):
        print(f"  {key:20s}: Tensor {str(list(value.shape)):30s} {str(value.dtype)}")
    else:
        print(f"  {key:20s}: {type(value).__name__}")

# 前几条边
print("\n" + "=" * 60)
print("前5条边")
print("=" * 60)
for i in range(min(5, num_edges)):
    src = data.src[i].item()
    dst = data.dst[i].item()
    if hasattr(data, 't') and data.t is not None:
        t = data.t[i].item()
        print(f"  边 {i}: 节点 {src} -> 节点 {dst} (时间: {t})")
    else:
        print(f"  边 {i}: 节点 {src} -> 节点 {dst}")

print("\n完成！")

