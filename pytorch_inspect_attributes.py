#!/usr/bin/env python3
"""
如何查看 PyTorch 对象的所有属性
"""

import torch
from torch_geometric.data import Data, TemporalData


def inspect_object_attributes(obj, obj_name="对象"):
    """查看对象的所有属性"""
    
    print("=" * 80)
    print(f"查看 {obj_name} 的属性")
    print("=" * 80)
    
    # 方法 1: 使用 dir() - 获取所有属性和方法
    print("\n【方法 1: 使用 dir() - 所有属性和方法】")
    all_attrs = dir(obj)
    print(f"总共有 {len(all_attrs)} 个属性和方法")
    print("前20个:", all_attrs[:20])
    
    # 方法 2: 过滤出属性（排除私有属性和方法）
    print("\n【方法 2: 过滤出公共属性（排除私有属性和方法）】")
    public_attrs = [attr for attr in dir(obj) 
                    if not attr.startswith('_') and not callable(getattr(obj, attr))]
    print(f"公共属性 ({len(public_attrs)} 个):")
    for attr in public_attrs[:20]:  # 只显示前20个
        try:
            value = getattr(obj, attr)
            if isinstance(value, torch.Tensor):
                print(f"  {attr:30s}: Tensor {list(value.shape)}")
            else:
                print(f"  {attr:30s}: {type(value).__name__} = {str(value)[:50]}")
        except:
            print(f"  {attr:30s}: (无法访问)")
    
    # 方法 3: 使用 vars() 或 __dict__ - 获取实例属性
    print("\n【方法 3: 使用 vars() 或 __dict__ - 实例属性】")
    try:
        instance_attrs = vars(obj)
        print(f"实例属性 ({len(instance_attrs)} 个):")
        for key, value in list(instance_attrs.items())[:20]:
            if isinstance(value, torch.Tensor):
                print(f"  {key:30s}: Tensor {list(value.shape)}")
            else:
                print(f"  {key:30s}: {type(value).__name__}")
    except TypeError:
        print("  对象不支持 vars()")
    
    # 方法 4: 对于 PyTorch Geometric Data 对象，使用 _store
    print("\n【方法 4: 对于 PyG Data 对象，使用 _store 属性】")
    if hasattr(obj, '_store'):
        store = obj._store
        print(f"存储在 _store 中的属性 ({len(store)} 个):")
        for key in list(store.keys())[:20]:
            value = store[key]
            if isinstance(value, torch.Tensor):
                print(f"  {key:30s}: Tensor {list(value.shape)} ({value.dtype})")
            else:
                print(f"  {key:30s}: {type(value).__name__}")
    
    # 方法 5: 区分属性和方法
    print("\n【方法 5: 区分属性和方法】")
    attributes = []
    methods = []
    
    for attr in dir(obj):
        if attr.startswith('_'):
            continue
        try:
            value = getattr(obj, attr)
            if callable(value):
                methods.append(attr)
            else:
                attributes.append(attr)
        except:
            pass
    
    print(f"属性 ({len(attributes)} 个): {attributes[:10]}")
    print(f"方法 ({len(methods)} 个): {methods[:10]}")
    
    # 方法 6: 获取特定类型的属性（如所有 Tensor）
    print("\n【方法 6: 获取所有 Tensor 属性】")
    tensor_attrs = []
    for attr in dir(obj):
        if attr.startswith('_'):
            continue
        try:
            value = getattr(obj, attr)
            if isinstance(value, torch.Tensor):
                tensor_attrs.append((attr, value.shape, value.dtype))
        except:
            pass
    
    print(f"Tensor 属性 ({len(tensor_attrs)} 个):")
    for attr, shape, dtype in tensor_attrs[:10]:
        print(f"  {attr:30s}: shape={shape}, dtype={dtype}")
    
    return {
        'all_attrs': all_attrs,
        'public_attrs': public_attrs,
        'tensor_attrs': tensor_attrs,
        'attributes': attributes,
        'methods': methods
    }


def inspect_pyg_data(data):
    """专门用于查看 PyTorch Geometric Data 对象的属性"""
    print("=" * 80)
    print("PyTorch Geometric Data 对象属性查看")
    print("=" * 80)
    
    # 方法 1: 使用 _store（最直接）
    print("\n【方法 1: 使用 _store（推荐）】")
    if hasattr(data, '_store'):
        for key in data._store.keys():
            value = data._store[key]
            if isinstance(value, torch.Tensor):
                print(f"  {key:30s}: Tensor {list(value.shape):20s} {str(value.dtype):10s}")
            else:
                print(f"  {key:30s}: {type(value).__name__}")
    
    # 方法 2: 使用 keys() 方法（如果支持）
    print("\n【方法 2: 使用 keys() 方法】")
    if hasattr(data, 'keys'):
        for key in data.keys():
            value = data[key]
            if isinstance(value, torch.Tensor):
                print(f"  {key:30s}: Tensor {list(value.shape)}")
    
    # 方法 3: 使用 items() 方法（如果支持）
    print("\n【方法 3: 使用 items() 方法】")
    if hasattr(data, 'items'):
        for key, value in data.items():
            if isinstance(value, torch.Tensor):
                print(f"  {key:30s}: Tensor {list(value.shape)}")
    
    # 方法 4: 检查是否是 Data 或 TemporalData
    print("\n【方法 4: 对象类型和基本信息】")
    print(f"  类型: {type(data).__name__}")
    if isinstance(data, Data):
        print(f"  节点数: {data.num_nodes}")
        print(f"  边数: {data.num_edges if hasattr(data, 'num_edges') else 'N/A'}")
    if isinstance(data, TemporalData):
        print(f"  事件数: {data.num_events}")


def quick_inspect(obj):
    """快速查看对象属性的简化版本"""
    print("=" * 80)
    print("快速查看对象属性")
    print("=" * 80)
    
    # 对于 PyG Data 对象
    if hasattr(obj, '_store'):
        print("\n存储在 _store 中的属性:")
        for key in obj._store.keys():
            value = obj._store[key]
            if isinstance(value, torch.Tensor):
                print(f"  {key}: {list(value.shape)}")
            else:
                print(f"  {key}: {type(value).__name__}")
    
    # 对于普通对象
    else:
        print("\n公共属性:")
        for attr in dir(obj):
            if not attr.startswith('_') and not callable(getattr(obj, attr)):
                try:
                    value = getattr(obj, attr)
                    if isinstance(value, torch.Tensor):
                        print(f"  {attr}: Tensor {list(value.shape)}")
                    else:
                        print(f"  {attr}: {type(value).__name__}")
                except:
                    pass


if __name__ == "__main__":
    # 示例 1: 创建一个简单的 Data 对象
    print("\n" + "="*80)
    print("示例 1: PyTorch Geometric Data 对象")
    print("="*80)
    
    data = Data(
        x=torch.randn(10, 5),  # 10个节点，每个5维特征
        edge_index=torch.tensor([[0, 1, 2], [1, 2, 0]]),
        y=torch.tensor([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
    )
    
    inspect_pyg_data(data)
    
    # 示例 2: 创建一个 TemporalData 对象
    print("\n" + "="*80)
    print("示例 2: TemporalData 对象")
    print("="*80)
    
    temporal_data = TemporalData(
        src=torch.tensor([0, 1, 2, 3]),
        dst=torch.tensor([1, 2, 3, 0]),
        t=torch.tensor([100, 200, 300, 400]),
        msg=torch.randn(4, 10)
    )
    
    inspect_pyg_data(temporal_data)
    
    # 示例 3: 普通对象
    print("\n" + "="*80)
    print("示例 3: 普通 Python 对象")
    print("="*80)
    
    class MyObject:
        def __init__(self):
            self.tensor_attr = torch.tensor([1, 2, 3])
            self.int_attr = 42
            self.str_attr = "hello"
        
        def my_method(self):
            pass
    
    my_obj = MyObject()
    inspect_object_attributes(my_obj, "MyObject")
    
    # 示例 4: 快速查看
    print("\n" + "="*80)
    print("示例 4: 快速查看（推荐用于日常使用）")
    print("="*80)
    quick_inspect(data)
    
    print("\n" + "="*80)
    print("总结")
    print("="*80)
    print("""
最常用的方法：

1. 对于 PyTorch Geometric Data 对象：
   - data._store.keys()  # 获取所有属性名
   - data._store['attr_name']  # 访问属性
   - for key in data.keys(): ...  # 遍历属性

2. 对于普通对象：
   - dir(obj)  # 获取所有属性和方法
   - vars(obj) 或 obj.__dict__  # 获取实例属性
   - [attr for attr in dir(obj) if not attr.startswith('_')]  # 过滤公共属性

3. 快速查看 Tensor 属性：
   - [attr for attr in dir(obj) if isinstance(getattr(obj, attr), torch.Tensor)]
    """)

