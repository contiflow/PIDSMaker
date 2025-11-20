import os
import json
import random
import re
from collections import defaultdict, deque


def read_edges(filename):
    """读取文件并返回包含行号、原始内容和节点信息的边列表"""
    edges = []
    with open(filename, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):  # 行号从1开始
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                edges.append({
                    "line": line_num,
                    "original": line,  # 保留原始行内容用于输出
                    "subject": data["subject"],
                    "object": data["object"]
                })
            except json.JSONDecodeError:
                print(f"警告：第{line_num}行格式不正确，已跳过")
    return edges

def build_bidirectional_graph(edges):
    """根据边列表构建双向图（每个节点包含其所有邻居）"""
    graph = defaultdict(set)
    for edge in edges:
        s = edge["subject"]
        o = edge["object"]
        graph[s].add(o)  # 从subject到object的连接
        graph[o].add(s)  # 从object到subject的连接（双向）
    return graph

def compute_connected_components(graph):
    """计算图中所有联通分量及其大小，并打印结果"""
    visited = set()
    component_sizes = {}
    components = []  # 用于存储所有连通分量
    
    for node in graph:
        if node not in visited:
            # 使用BFS找到所有联通节点
            queue = deque([node])
            visited.add(node)
            component = [node]
            
            while queue:
                current = queue.popleft()
                for neighbor in graph[current]:
                    if neighbor not in visited:
                        visited.add(neighbor)
                        component.append(neighbor)
                        queue.append(neighbor)
            
            # 记录该联通分量
            component_size = len(component)
            components.append((component, component_size))
            
            # 记录该联通分量中所有节点的分量大小
            for n in component:
                component_sizes[n] = component_size
    
    # 打印连通分量信息
    print(f"图中共有 {len(components)} 个连通分量")
    
    return component_sizes

def random_walk(start_node, max_length, graph, component_sizes):
    """从起始节点开始随机游走，生成不超过max_length且无重复节点的序列"""
    if start_node not in graph:
        return [start_node], {start_node}  # 返回序列和包含自身的集合
    
    # 获取联通分量大小，确保max_length不超过此值
    component_size = component_sizes.get(start_node, 1)
    actual_max_length = min(max_length, component_size)
    
    walk_sequence = [start_node]
    visited = set(walk_sequence)  # 用于跟踪已访问的节点
    current_node = start_node
    
    while len(visited) < actual_max_length:        
        next_node = random.choice([n for n in graph[current_node]])
        walk_sequence.append(next_node)
        visited.add(next_node)
        current_node = next_node
    
    return walk_sequence, visited  # 返回序列和访问过的节点集合

def get_relevant_edges(sequence, edges):
    """筛选出序列中节点涉及的所有边，并按行号排序"""
    nodes_in_sequence = set(sequence)
    # 筛选边：subject和object都在序列节点中
    relevant = [edge for edge in edges 
                if edge["subject"] in nodes_in_sequence 
                and edge["object"] in nodes_in_sequence]
    # 按行号升序排序
    return sorted(relevant, key=lambda x: x["line"])

def is_ip_address(node):
    """判断节点是否为IPv4或IPv6地址格式"""
    # IPv4格式: 4组数字，空格分隔（如"142 20 56 251 58652"）
    ipv4_pattern = r'^\d+(\s+\d+){4}$'  # 5个数字部分，用空格分隔
    # IPv6格式: 6组十六进制数，空格分隔（如"fe80 9171 96f6 7c9e 64b6 52085"）
    ipv6_pattern = r'^[0-9a-fA-F]+(\s+[0-9a-fA-F]+){5}$'  # 6个十六进制部分，用空格分隔
    
    return bool(re.match(ipv4_pattern, node) or re.match(ipv6_pattern, node))

if __name__ == "__main__":
    # 设置随机种子，确保结果可复现
    random.seed(42)
    
    # 配置参数
    folder_path = "./optc/rq3-jsonl/"  # 输入文件夹路径
    output_folder_path = './optc/random-seq'
    os.makedirs(output_folder_path, exist_ok=True)

    max_sequence_length = 10  # 最大序列长度
    
    # 获取文件夹中所有文件
    try:
        files = [f for f in os.listdir(folder_path) 
                if os.path.isfile(os.path.join(folder_path, f)) 
                and f.endswith(".jsonl")]  # 只处理jsonl文件
    except Exception as e:
        print(f"读取文件夹失败: {e}")
        exit()
    
    if not files:
        print(f"在 {folder_path} 中未找到任何jsonl文件")
        exit()
    
    # 遍历处理每个文件
    for file_idx, filename in enumerate(files, 1):
        file_path = os.path.join(folder_path, filename)
        print(f"\n{'='*50}")
        print(f"处理文件 {file_idx}/{len(files)}: {filename}")
        print(f"{'='*50}\n")
        
        # 步骤1：读取边数据
        edges = read_edges(file_path)
        if not edges:
            print(f"文件 {filename} 未读取到有效数据，跳过")
            continue
        
        # 步骤2：构建双向图
        graph = build_bidirectional_graph(edges)
        if not graph:
            print(f"文件 {filename} 构建图失败，跳过")
            continue
        
        # 步骤3：计算所有联通分量大小
        component_sizes = compute_connected_components(graph)
        
        # 步骤4：处理节点列表，过滤IP地址
        all_nodes = list(graph.keys())
        print(f"原始总节点数: {len(all_nodes)}")
        
        # 过滤掉IPv4和IPv6地址格式的节点
        filtered_nodes = [node for node in all_nodes if not is_ip_address(node)]
        print(f"过滤IP地址后节点数: {len(filtered_nodes)}")
        
        # 使用所有过滤后的节点
        all_nodes = filtered_nodes
        print(f"最终处理的节点数: {len(all_nodes)}\n")
        
        # 收集所有需要保存的edge["original"]
        original_edges_list = []
        
        # 创建集合跟踪已访问过的节点
        visited_nodes = set()
        
        for i, start_node in enumerate(all_nodes, 1):
            # 只对未访问过的节点执行随机游走
            if start_node in visited_nodes:
                continue
            
            # 执行随机游走，获取序列和访问过的节点
            node_sequence, newly_visited = random_walk(start_node, max_sequence_length, graph, component_sizes)
            
            # 将新访问的节点添加到总访问集合
            visited_nodes.update(newly_visited)
            
            # 筛选并排序相关边
            relevant_edges = get_relevant_edges(node_sequence, edges)
            
            # 收集结果
            temp = []
            for edge in relevant_edges:
                original = edge.get("original")
                try:
                    if original:
                        original_json = json.loads(original)
                        temp.append(original_json)
                except json.JSONDecodeError:
                    print(f"警告：无法解析edge['original']为JSON: {original}")
            original_edges_list.append(temp)
            
            # 检查是否所有节点都已访问
            if len(visited_nodes) >= len(all_nodes):
                print(f"所有节点已访问完毕，共执行 {i} 次随机游走")
                break


        # 保存结果为JSON列表
        output_filename = os.path.splitext(filename)[0] + f"_{max_sequence_length}.jsonl"
        output_path = os.path.join(output_folder_path, output_filename)
        
        try:
            with open(output_path, 'w', encoding='utf-8') as f:
                for item in original_edges_list:
                    f.write(json.dumps(item, ensure_ascii=False) + '\n')
            print(f"\n结果已保存至: {output_path}")
            print(f"共保存 {len(original_edges_list)} 条边数据")
        except Exception as e:
            print(f"保存结果失败: {e}")
