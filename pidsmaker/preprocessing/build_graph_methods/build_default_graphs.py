import hashlib
import json
import os
import random
from collections import defaultdict, deque
from datetime import datetime, timedelta

import networkx as nx
import torch

import pidsmaker.mimicry as mimicry
from pidsmaker.config import get_darpa_tc_node_feats_from_cfg, get_days_from_cfg
from pidsmaker.utils.dataset_utils import get_rel2id
from pidsmaker.utils.utils import (
    datetime_to_ns_time_US,
    get_split_to_files,
    init_database_connection,
    log,
    log_start,
    log_tqdm,
    ns_time_to_datetime_US,
    stringtomd5,
)


def compute_indexid2msg(cfg):
    """
    Returns a dict that maps {
        node_index_id => [node type, feature msg(concatenated string of features)],
    }
    """
    cur, _ = init_database_connection(cfg)

    use_hashed_label = cfg.preprocessing.build_graphs.use_hashed_label
    node_label_features = get_darpa_tc_node_feats_from_cfg(cfg)
    indexid2msg = {}

    def get_label_str_from_features(attrs, node_type):
        label_str = " ".join([attrs[label_used] for label_used in node_label_features[node_type]])
        if use_hashed_label:
            label_str = stringtomd5(label_str)
        return label_str

    # netflow
    sql = """
        select * from netflow_node_table;
        """
    cur.execute(sql)
    records = cur.fetchall()

    log(f"Number of netflow nodes: {len(records)}")

    for i in records:
        attrs = {
            "type": "netflow",
            "local_ip": str(i[2]),
            "local_port": str(i[3]),
            "remote_ip": str(i[4]),
            "remote_port": str(i[5]),
        }
        index_id = str(i[-1])
        node_type = attrs["type"]
        label_str = get_label_str_from_features(attrs, node_type)

        indexid2msg[index_id] = [node_type, label_str]

    # subject
    sql = """
    select * from subject_node_table;
    """
    cur.execute(sql)
    records = cur.fetchall()

    log(f"Number of process nodes: {len(records)}")

    for i in records:
        attrs = {"type": "subject", "path": str(i[2]), "cmd_line": str(i[3])}
        index_id = str(i[-1])
        node_type = attrs["type"]
        label_str = get_label_str_from_features(attrs, node_type)

        indexid2msg[index_id] = [node_type, label_str]

    # file
    sql = """
    select * from file_node_table;
    """
    cur.execute(sql)
    records = cur.fetchall()

    log(f"Number of file nodes: {len(records)}")

    for i in records:
        attrs = {"type": "file", "path": str(i[2])}
        index_id = str(i[-1])
        node_type = attrs["type"]
        label_str = get_label_str_from_features(attrs, node_type)

        indexid2msg[index_id] = [node_type, label_str]

    return indexid2msg  # {index_id: [node_type, msg]}


def save_indexid2msg(indexid2msg, split2nodes, cfg):
    """
    The saving must occur after the graph construction, because some edge types
    are not considered and this results in some nodes that are not used in the pipeline.
    These nodes must be removed before storing to disk to avoid future errors.
    """
    all_nodes = set().union(*(split2nodes[split] for split in ["train", "val", "test"]))
    indexid2msg = {k: v for k, v in indexid2msg.items() if k in all_nodes}

    out_dir = cfg.preprocessing.build_graphs._dicts_dir
    os.makedirs(out_dir, exist_ok=True)
    log("Saving indexid2msg to disk...")
    torch.save(indexid2msg, os.path.join(out_dir, "indexid2msg.pkl"))


def compute_and_save_split2nodes(cfg):
    """
    Returns a dict that maps {
        "train" => nodes in train,
        "test" => nodes in test,
        "val" => nodes in val,
    }
    """
    split_to_files = get_split_to_files(cfg, cfg.preprocessing.build_graphs._graphs_dir)
    split2nodes = defaultdict(set)

    for split, files in split_to_files.items():
        graph_paths = [path for path in files if not path.endswith(".jsonl")]
        graph_list = [torch.load(path) for path in graph_paths]
        for G in log_tqdm(graph_list, desc=f"Check nodes in {split} set"):
            for node in G.nodes():
                split2nodes[split].add(node)
    split2nodes = dict(split2nodes)

    out_dir = cfg.preprocessing.build_graphs._dicts_dir
    os.makedirs(out_dir, exist_ok=True)
    log("Saving split2nodes to disk...")
    torch.save(split2nodes, os.path.join(out_dir, "split2nodes.pkl"))

    return split2nodes


def _build_adjacency_from_edges(edge_list, node_info):
    graph = defaultdict(set)
    for edge in edge_list:
        src = edge["src"]
        dst = edge["dst"]
        graph[src].add(dst)
        graph[dst].add(src)

    # Ensure isolated nodes are still present
    for node in node_info:
        graph.setdefault(node, set())
    return graph


def _compute_component_sizes(graph):
    component_sizes = {}
    visited = set()

    for node in graph:
        if node in visited:
            continue
        queue = deque([node])
        visited.add(node)
        component = []

        while queue:
            current = queue.popleft()
            component.append(current)
            for neighbor in graph[current]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)

        size = len(component)
        for idx in component:
            component_sizes[idx] = size

    return component_sizes


def _random_walk_sequence(start_node, max_length, graph, component_sizes, rng):
    if start_node not in graph or not graph[start_node]:
        return [start_node]

    component_size = component_sizes.get(start_node, 1)
    walk_limit = max(1, min(max_length, component_size))

    sequence = [start_node]
    visited = set(sequence)
    current = start_node

    while len(sequence) < walk_limit:
        neighbors = [n for n in graph[current] if n not in visited]
        if not neighbors:
            break
        next_node = rng.choice(neighbors)
        sequence.append(next_node)
        visited.add(next_node)
        current = next_node

    return sequence


def _extract_edges_for_walk(edge_list, node_sequence):
    nodes = set(node_sequence)
    edges = [
        {
            "src": edge["src"],
            "dst": edge["dst"],
            "time": edge["time"],
            "label": edge["label"],
            "event_uuid": edge["event_uuid"],
        }
        for edge in edge_list
        if edge["src"] in nodes and edge["dst"] in nodes
    ]

    edges.sort(key=lambda e: e["time"])
    return edges


def generate_random_walks(edge_list, node_info, max_length=10, seed=None):
    if not edge_list:
        return []

    graph = _build_adjacency_from_edges(edge_list, node_info)
    if not graph:
        return []

    component_sizes = _compute_component_sizes(graph)
    rng = random.Random(seed)

    visited_nodes = set()
    walk_records = []

    for node in sorted(graph.keys()):
        if node in visited_nodes:
            continue
        sequence = _random_walk_sequence(node, max_length, graph, component_sizes, rng)
        visited_nodes.update(sequence)

        edges = _extract_edges_for_walk(edge_list, sequence)
        walk_records.append(
            {
                "nodes": sequence,
                "edges": edges,
            }
        )

    return walk_records


def generate_timestamps(start_time, end_time, interval_minutes):
    start = datetime.strptime(start_time, "%Y-%m-%d %H:%M:%S")
    end = datetime.strptime(end_time, "%Y-%m-%d %H:%M:%S")

    timestamps = []
    current_time = start
    while current_time <= end:
        timestamps.append(current_time.strftime("%Y-%m-%d %H:%M:%S"))
        current_time += timedelta(minutes=interval_minutes)
    timestamps.append(end)
    return timestamps


def gen_edge_fused_tw(indexid2msg, cfg):
    """
    生成边融合的时间窗口图。
    
    从数据库中查询事件，按时间窗口分组，并构建 NetworkX 图。
    如果启用边融合，会将相同节点间的连续相同类型边合并为单条边。
    
    Args:
        indexid2msg: 节点索引ID到节点信息的映射字典
        cfg: 配置对象，包含数据预处理和图构建的配置参数
    """
    # 初始化数据库连接和边类型过滤器
    cur, _ = init_database_connection(cfg)
    rel2id = get_rel2id(cfg)
    include_edge_type = rel2id

    # 加载模拟攻击边（mimicry edges），用于数据增强
    mimicry_edge_num = cfg.preprocessing.build_graphs.mimicry_edge_num
    if mimicry_edge_num is not None and mimicry_edge_num > 0:
        attack_mimicry_events = mimicry.gen_mimicry_edges(cfg)
    else:
        attack_mimicry_events = defaultdict(list)

    def get_batches(arr, batch_size):
        """将数组分批处理，用于内存优化"""
        for i in range(0, len(arr), batch_size):
            yield arr[i : i + batch_size]

    # 获取要处理的天数列表
    days = get_days_from_cfg(cfg)

    log("Building graphs...")
    max_random_walk_length = max(
        1, getattr(cfg.preprocessing.build_graphs, "random_walk_max_length", 10)
    )

    # 按天循环处理数据
    for day in days:
        date_start = cfg.dataset.year_month + "-" + str(day) + " 00:00:00"
        date_stop = cfg.dataset.year_month + "-" + str(day + 1) + " 00:00:00"

        timestamps = [date_start, date_stop]
        test_mode_set_done = False

        # 处理每个时间间隔
        for i in range(0, len(timestamps) - 1):
            start = timestamps[i]
            stop = timestamps[i + 1]
            start_ns_timestamp = datetime_to_ns_time_US(start)
            end_ns_timestamp = datetime_to_ns_time_US(stop)

            # 在当前时间窗口内插入模拟攻击事件（如果启用）
            attack_index = 0
            mimicry_events = []
            for attack_tuple in cfg.dataset.attack_to_time_window:
                attack = attack_tuple[0]
                attack_start_time = datetime_to_ns_time_US(attack_tuple[1])
                attack_end_time = datetime_to_ns_time_US(attack_tuple[2])

                if mimicry_edge_num > 0 and (
                    attack_start_time >= start_ns_timestamp and attack_end_time <= end_ns_timestamp
                ):
                    log(
                        f"Insert mimicry events into attack {attack_index} when building graphs from {date_start} to {date_stop}"
                    )
                    mimicry_events.extend(attack_mimicry_events[attack_index])
                attack_index += 1

            # 从数据库查询指定时间范围内的事件
            sql = """
            select * from event_table
            where
                  timestamp_rec>'%s' and timestamp_rec<'%s'
                   ORDER BY timestamp_rec, event_uuid;
            """ % (start_ns_timestamp, end_ns_timestamp)
            cur.execute(sql)
            events = cur.fetchall()

            if len(events) == 0:
                continue

            # 过滤事件：只保留配置中指定的边类型
            events_list = []
            for (
                src_node,
                src_index_id,
                operation,
                dst_node,
                dst_index_id,
                event_uuid,
                timestamp_rec,
                _id,
            ) in events:
                if operation in include_edge_type:
                    event_tuple = (
                        src_node,
                        src_index_id,
                        operation,
                        dst_node,
                        dst_index_id,
                        event_uuid,
                        timestamp_rec,
                        _id,
                    )
                    events_list.append(event_tuple)

            # 将模拟攻击事件添加到事件列表
            for (
                src_node,
                src_index_id,
                operation,
                dst_node,
                dst_index_id,
                event_uuid,
                timestamp_rec,
                _id,
            ) in mimicry_events:
                if operation in include_edge_type:
                    event_tuple = (
                        src_node,
                        src_index_id,
                        operation,
                        dst_node,
                        dst_index_id,
                        event_uuid,
                        timestamp_rec,
                        _id,
                    )
                    events_list.append(event_tuple)

            # 按时间窗口分批处理事件，减少内存占用
            start_time = events_list[0][-2]  # 当前时间窗口的起始时间
            temp_list = []  # 当前时间窗口内的事件列表
            BATCH = 1024  # 批处理大小
            window_size_in_sec = cfg.preprocessing.build_graphs.time_window_size * 60_000_000_000  # 时间窗口大小（纳秒）

            last_batch = False
            # 分批处理事件，每批最多 BATCH 条
            for batch_edges in get_batches(events_list, BATCH):
                for j in batch_edges:
                    temp_list.append(j)

                # 判断是否为最后一批
                if (len(batch_edges) < BATCH) or (temp_list[-1] == events_list[-1]):
                    last_batch = True

                # 如果达到时间窗口大小或处理完所有事件，构建图
                if (batch_edges[-1][-2] > start_time + window_size_in_sec) or last_batch:
                    time_interval = (
                        ns_time_to_datetime_US(start_time)
                        + "~"
                        + ns_time_to_datetime_US(batch_edges[-1][-2])
                    )

                    # log(f"Start create edge fused time window graph for {time_interval}")

                    # 构建节点和边信息
                    node_info = {}  # 节点ID到节点信息的映射
                    edge_list = []  # 最终的边列表
                    
                    if cfg.preprocessing.build_graphs.fuse_edge:
                        # 边融合模式：将相同节点间的连续相同类型边合并
                        edge_info = {}  # (src, dst) -> [(timestamp, operation, event_uuid), ...]
                        
                        # 收集所有事件，按边分组
                        for (
                            src_node,
                            src_index_id,
                            operation,
                            dst_node,
                            dst_index_id,
                            event_uuid,
                            timestamp_rec,
                            _id,
                        ) in temp_list:
                            # 记录节点信息
                            if src_index_id not in node_info:
                                node_type, label = indexid2msg[src_index_id]
                                node_info[src_index_id] = {
                                    "label": label,
                                    "node_type": node_type,
                                }
                            if dst_index_id not in node_info:
                                node_type, label = indexid2msg[dst_index_id]
                                node_info[dst_index_id] = {
                                    "label": label,
                                    "node_type": node_type,
                                }

                            # 按边（src, dst）分组事件
                            if (src_index_id, dst_index_id) not in edge_info:
                                edge_info[(src_index_id, dst_index_id)] = []

                            edge_info[(src_index_id, dst_index_id)].append(
                                (timestamp_rec, operation, event_uuid)
                            )

                        # 对每条边进行融合：只保留类型变化的第一个事件
                        for (src, dst), data in edge_info.items():
                            # 按时间戳排序
                            sorted_data = sorted(data, key=lambda x: x[0])
                            operation_list = [entry[1] for entry in sorted_data]

                            # 找出类型变化的索引位置（每种类型只保留第一次出现）
                            indices = []
                            current_type = None
                            current_start_index = None

                            for idx, item in enumerate(operation_list):
                                if item == current_type:
                                    # 相同类型，跳过（融合）
                                    continue
                                else:
                                    # 类型变化，记录上一个类型的起始位置
                                    if current_type is not None and current_start_index is not None:
                                        indices.append(current_start_index)
                                    current_type = item
                                    current_start_index = idx

                            # 记录最后一个类型
                            if current_type is not None and current_start_index is not None:
                                indices.append(current_start_index)

                            # 只添加类型变化时的边
                            for k in indices:
                                edge_list.append(
                                    {
                                        "src": src,
                                        "dst": dst,
                                        "time": sorted_data[k][0],
                                        "label": sorted_data[k][1],
                                        "event_uuid": sorted_data[k][2],
                                    }
                                )
                    else:
                        # 非融合模式：保留所有事件作为边
                        for (
                            src_node,
                            src_index_id,
                            operation,
                            dst_node,
                            dst_index_id,
                            event_uuid,
                            timestamp_rec,
                            _id,
                        ) in temp_list:
                            # 记录节点信息
                            if src_index_id not in node_info:
                                node_type, label = indexid2msg[src_index_id]
                                node_info[src_index_id] = {
                                    "label": label,
                                    "node_type": node_type,
                                }
                            if dst_index_id not in node_info:
                                node_type, label = indexid2msg[dst_index_id]
                                node_info[dst_index_id] = {
                                    "label": label,
                                    "node_type": node_type,
                                }

                            # 直接添加所有边（不融合）
                            edge_list.append(
                                {
                                    "src": src_index_id,
                                    "dst": dst_index_id,
                                    "time": timestamp_rec,
                                    "label": operation,
                                    "event_uuid": event_uuid,
                                }
                            )

                    # 构建 NetworkX 有向多重图
                    graph = nx.MultiDiGraph()

                    # 添加节点
                    for node, info in node_info.items():
                        graph.add_node(node, node_type=info["node_type"], label=info["label"])

                    # 添加边
                    for i, edge in enumerate(edge_list):
                        graph.add_edge(
                            edge["src"],
                            edge["dst"],
                            event_uuid=edge["event_uuid"],
                            time=edge["time"],
                            label=edge["label"],
                            y=0,
                        )

                        # 测试模式限制：只保留前 NUM_TEST_EDGES 条边
                        NUM_TEST_EDGES = 2000
                        if cfg._test_mode and i >= NUM_TEST_EDGES:
                            break

                    # 保存图到文件
                    date_dir = f"{cfg.preprocessing.build_graphs._graphs_dir}/graph_{day}/"
                    os.makedirs(date_dir, exist_ok=True)
                    graph_name = f"{date_dir}/{time_interval}"

                    # log(f"Saving graph for {time_interval}")
                    torch.save(graph, graph_name)

                    # log(f"[{time_interval}] Num of edges: {len(edge_list)}")
                    # log(f"[{time_interval}] Num of events: {len(temp_list)}")
                    # log(f"[{time_interval}] Num of nodes: {len(node_info.keys())}")

                    seed_value = int(
                        hashlib.sha256(time_interval.encode("utf-8")).hexdigest(), 16
                    ) % (2**32)
                    random_walks = generate_random_walks(
                        edge_list,
                        node_info,
                        max_length=max_random_walk_length,
                        seed=seed_value,
                    )
                    random_walk_file = f"{graph_name}_random_walks.jsonl"
                    with open(random_walk_file, "w", encoding="utf-8") as rw_f:
                        for walk in random_walks:
                            rw_f.write(json.dumps(walk, ensure_ascii=False) + "\n")
                    
                    # 更新下一个时间窗口的起始时间
                    start_time = batch_edges[-1][-2]
                    temp_list.clear()

                    # 测试模式：只处理第一个图
                    if cfg._test_mode:
                        test_mode_set_done = True
                        break


def main(cfg):
    log_start(__file__)

    indexid2msg = compute_indexid2msg(cfg=cfg)

    gen_edge_fused_tw(indexid2msg=indexid2msg, cfg=cfg)

    split2nodes = compute_and_save_split2nodes(cfg)
    save_indexid2msg(indexid2msg, split2nodes, cfg)
