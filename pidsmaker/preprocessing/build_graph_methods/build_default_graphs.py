import os
import random
import json
import re
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Set, Tuple, Union
from pathlib import Path

import networkx as nx
import torch
import requests

import pidsmaker.mimicry as mimicry
from pidsmaker.config import get_darpa_tc_node_feats_from_cfg, get_train_days_from_cfg, get_days_from_cfg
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
        node => [node type, feature msg],
    }
    """
    cur, connect = init_database_connection(cfg)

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
        graph_list = [torch.load(path) for path in files]
        for G in log_tqdm(graph_list, desc=f"Check nodes in {split} set"):
            for node in G.nodes():
                split2nodes[split].add(node)
    split2nodes = dict(split2nodes)

    out_dir = cfg.preprocessing.build_graphs._dicts_dir
    os.makedirs(out_dir, exist_ok=True)
    log("Saving split2nodes to disk...")
    torch.save(split2nodes, os.path.join(out_dir, "split2nodes.pkl"))

    return split2nodes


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
    cur, connect = init_database_connection(cfg)
    rel2id = get_rel2id(cfg)
    include_edge_type = rel2id

    mimicry_edge_num = cfg.preprocessing.build_graphs.mimicry_edge_num
    if mimicry_edge_num is not None and mimicry_edge_num > 0:
        attack_mimicry_events = mimicry.gen_mimicry_edges(cfg)
    else:
        attack_mimicry_events = defaultdict(list)

    def get_batches(arr, batch_size):
        for i in range(0, len(arr), batch_size):
            yield arr[i : i + batch_size]

    # In test mode, we ensure to get 1 TW in each set
    days = get_days_from_cfg(cfg)

    log("Building graphs...")
    for day in days:
        date_start = cfg.dataset.year_month + "-" + str(day) + " 00:00:00"
        date_stop = cfg.dataset.year_month + "-" + str(day + 1) + " 00:00:00"

        timestamps = [date_start, date_stop]
        test_mode_set_done = False

        for i in range(0, len(timestamps) - 1):
            start = timestamps[i]
            stop = timestamps[i + 1]
            start_ns_timestamp = datetime_to_ns_time_US(start)
            end_ns_timestamp = datetime_to_ns_time_US(stop)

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

            start_time = events_list[0][-2]
            temp_list = []
            BATCH = 1024
            window_size_in_ns = cfg.preprocessing.build_graphs.time_window_size * 60_000_000_000

            last_batch = False
            for batch_edges in get_batches(events_list, BATCH):
                for j in batch_edges:
                    temp_list.append(j)

                if (len(batch_edges) < BATCH) or (temp_list[-1] == events_list[-1]):
                    last_batch = True

                if (batch_edges[-1][-2] > start_time + window_size_in_ns) or last_batch:
                    time_interval = (
                        ns_time_to_datetime_US(start_time)
                        + "~"
                        + ns_time_to_datetime_US(batch_edges[-1][-2])
                    )

                    # log(f"Start create edge fused time window graph for {time_interval}")

                    node_info = {}
                    edge_list = []
                    if cfg.preprocessing.build_graphs.fuse_edge:
                        edge_info = {}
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

                            if (src_index_id, dst_index_id) not in edge_info:
                                edge_info[(src_index_id, dst_index_id)] = []

                            edge_info[(src_index_id, dst_index_id)].append(
                                (timestamp_rec, operation, event_uuid)
                            )

                        for (src, dst), data in edge_info.items():
                            sorted_data = sorted(data, key=lambda x: x[0])
                            operation_list = [entry[1] for entry in sorted_data]

                            indices = []
                            current_type = None
                            current_start_index = None

                            for idx, item in enumerate(operation_list):
                                if item == current_type:
                                    continue
                                else:
                                    if current_type is not None and current_start_index is not None:
                                        indices.append(current_start_index)
                                    current_type = item
                                    current_start_index = idx

                            if current_type is not None and current_start_index is not None:
                                indices.append(current_start_index)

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

                            edge_list.append(
                                {
                                    "src": src_index_id,
                                    "dst": dst_index_id,
                                    "time": timestamp_rec,
                                    "label": operation,
                                    "event_uuid": event_uuid,
                                }
                            )

                    # log(f"Start creating graph for {time_interval}")
                    graph = nx.MultiDiGraph()

                    for node, info in node_info.items():
                        graph.add_node(node, node_type=info["node_type"], label=info["label"])

                    for i, edge in enumerate(edge_list):
                        graph.add_edge(
                            edge["src"],
                            edge["dst"],
                            event_uuid=edge["event_uuid"],
                            time=edge["time"],
                            label=edge["label"],
                            y=0,
                        )

                        # For unit tests, we only want few edges
                        NUM_TEST_EDGES = 2000
                        if cfg._test_mode and i >= NUM_TEST_EDGES:
                            break

                    date_dir = f"{cfg.preprocessing.build_graphs._graphs_dir}/graph_{day}/"
                    os.makedirs(date_dir, exist_ok=True)
                    graph_name = f"{date_dir}/{time_interval}"

                    # log(f"Saving graph for {time_interval}")
                    torch.save(graph, graph_name)

                    # log(f"[{time_interval}] Num of edges: {len(edge_list)}")
                    # log(f"[{time_interval}] Num of events: {len(temp_list)}")
                    # log(f"[{time_interval}] Num of nodes: {len(node_info.keys())}")
                    start_time = batch_edges[-1][-2]
                    temp_list.clear()

                    # For unit tests, we only edges from the first graph
                    if cfg._test_mode:
                        test_mode_set_done = True
                        break


# ========================== Edge Augmentation Functions ==========================
def extract_events_from_graph(graph: nx.MultiDiGraph) -> List[Dict[str, object]]:
    """
    Extract events from a NetworkX graph and convert to event format.
    Each edge in the graph represents an event with subject, event_type, and object.
    
    Args:
        graph: NetworkX MultiDiGraph with edges containing 'label' (event_type) and 'time' attributes
        
    Returns:
        List of event dictionaries in time order
    """
    events = []
    for src, dst, edge_data in graph.edges(data=True):
        event = {
            "subject": str(src),
            "event_type": edge_data.get("label", "UNKNOWN"),
            "object": str(dst),
            "timestamp_rec": edge_data.get("time", 0),
            "event_uuid": edge_data.get("event_uuid", ""),
        }
        events.append(event)
    
    # Sort by timestamp
    events.sort(key=lambda x: x["timestamp_rec"])
    return events


def build_bidirectional_graph_from_events(events: List[Dict[str, object]]) -> Dict[str, Set[str]]:
    """
    Build an undirected/bidirectional adjacency set using subject and object.
    This is used for random walk sampling.
    """
    graph: Dict[str, Set[str]] = defaultdict(set)
    for event in events:
        subject = str(event["subject"])
        obj = str(event["object"])
        graph[subject].add(obj)
        graph[obj].add(subject)
    return graph


def compute_connected_components(graph: Dict[str, Set[str]]) -> Dict[str, int]:
    """
    Compute connected components; return a mapping node -> component_size.
    """
    from collections import deque
    
    visited: Set[str] = set()
    node_to_component_size: Dict[str, int] = {}
    
    for node in graph.keys():
        if node in visited:
            continue
        queue = deque([node])
        visited.add(node)
        component_nodes: List[str] = [node]
        
        while queue:
            cur = queue.popleft()
            for nxt in graph[cur]:
                if nxt not in visited:
                    visited.add(nxt)
                    component_nodes.append(nxt)
                    queue.append(nxt)
        
        comp_size = len(component_nodes)
        for n in component_nodes:
            node_to_component_size[n] = comp_size
    
    return node_to_component_size


def random_walk_unique_nodes(
    graph: Dict[str, Set[str]],
    component_sizes: Dict[str, int],
    start_node: str,
    max_length: int,
) -> List[str]:
    """
    Random walk without repeated nodes, bounded by connected component size.
    If a dead-end is reached, the walk stops early.
    """
    if start_node not in graph:
        return [start_node]
    
    comp_size = component_sizes.get(start_node, 1)
    actual_max_len = min(max_length, comp_size)
    
    walk: List[str] = [start_node]
    visited: Set[str] = set(walk)
    current = start_node
    
    while len(visited) < actual_max_len:
        neighbors = [n for n in graph[current] if n not in visited]
        if not neighbors:
            break
        nxt = random.choice(neighbors)
        walk.append(nxt)
        visited.add(nxt)
        current = nxt
    
    return walk


def extract_relevant_edges_for_sequence(
    sequence_nodes: List[str],
    events: List[Dict[str, object]],
) -> List[Dict[str, object]]:
    """
    Filter events related to the sequence nodes.
    An event is included if at least one endpoint (subject or object) is in the sequence.
    Duplicate edges (same subject, event_type, object) are deduplicated.
    """
    node_set = set(sequence_nodes)
    relevant = []
    seen_edges = set()  # Track (subject, event_type, object) tuples to deduplicate
    
    for event in events:
        subject = str(event["subject"])
        obj = str(event["object"])
        
        # Include events where at least one endpoint is in the walk sequence
        if subject in node_set or obj in node_set:
            edge_key = (subject, event["event_type"], obj)
            
            # Only add if we haven't seen this exact edge before
            if edge_key not in seen_edges:
                seen_edges.add(edge_key)
                relevant.append(event)
    
    return relevant


def format_events_for_prompt(events: List[Dict[str, object]]) -> str:
    """
    Convert events list into prompt-friendly lines: 'subject,event_type,object'
    """
    lines = []
    for e in events:
        subject = str(e["subject"])
        event_type = str(e["event_type"])
        obj = str(e["object"])
        lines.append(f"{subject},{event_type},{obj}")
    return "\n".join(lines)


def build_prompt(block_events: List[Dict[str, object]]) -> str:
    """
    Build the complete user prompt for edge augmentation.
    Uses the same prompt structure as plugin.py for consistency.
    """
    UNDERSTANDING_PROMPT = """You will be provided with a time-ordered sequence of system log entries. Each entry is denoted as a system event in the format: subject,event_type,object. Your task is to perform a comprehensive analysis based on three distinct dimensions:\n\n1. Temporal Analysis: Investigate the chronological order of events to identify sequential patterns between different events.\n2. Contextual Analysis: Model the context by constructing a neighborhood graph centered on a subject or object.\n3. Propagation Analysis: Track the propagation of system events from a subject or object to understand its evolutionary path."""
    
    RELATIONSHIPS_TASK_DESCRIPTION_PROMPT = """After the analysis, please provide potential causal relations between subjects or objects in descending order of confidence level (0-5). The output must be a json list: [{"subject": "", "object": "", "confidence level": %.2f}]"""
    
    base = UNDERSTANDING_PROMPT.strip()
    suffix = RELATIONSHIPS_TASK_DESCRIPTION_PROMPT.strip()
    events_text = format_events_for_prompt(block_events)
    return f"{base} {suffix}\n\n{events_text}"


def call_vllm_chat(
    api_url: str,
    model: str,
    prompt: str,
    api_key: Optional[str],
    request_timeout: int,
) -> str:
    """
    Call the vLLM chat completions endpoint.
    """
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 32768,
        "temperature": 0.8,
        "top_p": 0.95,
        "top_k": 20,
    }
    headers = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    
    resp = requests.post(
        f"{api_url.rstrip('/')}/v1/chat/completions",
        json=payload,
        headers=headers,
        timeout=request_timeout,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:500]}")
    data = resp.json()
    if "choices" not in data:
        raise KeyError(f"Missing 'choices' in response: {json.dumps(data)[:500]}")
    return data["choices"][0]["message"]["content"]


def extract_json_from_text(text: str) -> Optional[Union[dict, list]]:
    """
    Extract JSON object or array from text, handling markdown code blocks and plain JSON.
    """
    # Try to find JSON in markdown code blocks (```json ... ```)
    json_match = re.search(r'```json\s*(.*?)\s*```', text, re.DOTALL)
    if json_match:
        json_str = json_match.group(1).strip()
        try:
            return json.loads(json_str)
        except json.JSONDecodeError:
            pass
    
    # Try to find JSON in code blocks without language specified (``` ... ```)
    code_match = re.search(r'```\s*(.*?)\s*```', text, re.DOTALL)
    if code_match:
        json_str = code_match.group(1).strip()
        if json_str.startswith(('{', '[')):
            try:
                return json.loads(json_str)
            except json.JSONDecodeError:
                pass
    
    # Extract JSON array with balanced brackets
    bracket_start = text.find('[')
    if bracket_start >= 0:
        bracket_count = 0
        bracket_end = -1
        for i in range(bracket_start, len(text)):
            if text[i] == '[':
                bracket_count += 1
            elif text[i] == ']':
                bracket_count -= 1
                if bracket_count == 0:
                    bracket_end = i + 1
                    break
        
        if bracket_end > bracket_start:
            json_str = text[bracket_start:bracket_end].strip()
            try:
                parsed = json.loads(json_str)
                if isinstance(parsed, list):
                    return parsed
            except json.JSONDecodeError:
                pass
    
    return None


def parse_edge_answer(answer: str, confidence_threshold: float) -> List[Dict[str, object]]:
    """
    Parse edge (relationships) answer from LLM response.
    Extracts JSON array with {"subject": "", "object": "", "confidence level": }.
    Filters by confidence threshold.
    
    Returns:
        List of relationship dictionaries with confidence >= threshold
    """
    relationships = []
    json_data = extract_json_from_text(answer)
    
    if json_data and isinstance(json_data, list):
        for rel in json_data:
            if isinstance(rel, dict) and "subject" in rel and "object" in rel:
                confidence = rel.get("confidence level", rel.get("confidence_level", 0.0))
                if confidence >= confidence_threshold:
                    relationships.append({
                        "subject": rel.get("subject", ""),
                        "object": rel.get("object", ""),
                        "confidence_level": confidence,
                    })
    
    return relationships


def perform_sampling_from_events(
    events: List[Dict[str, object]],
    max_walk_len: int,
    rng_seed: int,
) -> List[List[Dict[str, object]]]:
    """
    Build graph, compute components, and perform a walk starting from each unvisited node.
    Returns list of edge lists (per-walk) in time order.
    """
    if not events:
        return []
    
    random.seed(rng_seed)
    graph = build_bidirectional_graph_from_events(events)
    component_sizes = compute_connected_components(graph)
    all_nodes = list(graph.keys())
    
    visited_nodes: Set[str] = set()
    sampled_edge_groups: List[List[Dict[str, object]]] = []
    
    for start_node in all_nodes:
        if start_node in visited_nodes:
            continue
        walk_nodes = random_walk_unique_nodes(graph, component_sizes, start_node, max_walk_len)
        visited_nodes.update(walk_nodes)
        relevant_edges = extract_relevant_edges_for_sequence(walk_nodes, events)
        if relevant_edges:
            sampled_edge_groups.append(relevant_edges)
    
    return sampled_edge_groups


def augment_graph_with_llm(
    graph: nx.MultiDiGraph,
    cfg,
    indexid2msg: Dict,
) -> nx.MultiDiGraph:
    """
    Augment a graph with new edges predicted by LLM.
    
    Args:
        graph: Original NetworkX MultiDiGraph
        cfg: Configuration object
        indexid2msg: Mapping from index_id to [node_type, label]
        
    Returns:
        Augmented graph with new edges added
    """
    # Get augmentation config with safe attribute access
    if not hasattr(cfg.preprocessing.build_graphs, 'edge_augmentation'):
        log("Edge augmentation config not found, using default values")
        # Use default values if config is missing
        api_url = "http://192.168.2.6:8000"
        model = "Qwen/Qwen3-30B-A3B-Instruct-2507"
        api_key = None
        timeout = 600
        max_walk_len = 10
        max_samples = 5
        confidence_threshold = 3.0
    else:
        aug_cfg = cfg.preprocessing.build_graphs.edge_augmentation
        api_url = aug_cfg.llm_api_url
        model = aug_cfg.llm_model
        api_key = getattr(aug_cfg, 'llm_api_key', None)
        if api_key is None or (isinstance(api_key, str) and api_key.lower() == 'null'):
            api_key = None
        timeout = aug_cfg.llm_timeout
        max_walk_len = aug_cfg.max_walk_len
        max_samples = aug_cfg.max_samples
        confidence_threshold = aug_cfg.confidence_threshold
    
    # Extract events from graph
    events = extract_events_from_graph(graph)
    if not events:
        log("No events found in graph, skipping augmentation")
        return graph
    
    # Perform sampling to get event sequences
    log(f"Performing random walk sampling on {len(events)} events...")
    sampled_edge_groups = perform_sampling_from_events(events, max_walk_len, rng_seed=42)
    
    # Limit samples
    if max_samples > 0:
        sampled_edge_groups = sampled_edge_groups[:max_samples]
    
    log(f"Processing {len(sampled_edge_groups)} samples with LLM...")
    
    # Collect all new edges
    new_edges = []
    existing_edges = set()
    
    # Track existing edges to avoid duplicates
    for src, dst, edge_data in graph.edges(data=True):
        edge_type = edge_data.get("label", "UNKNOWN")
        existing_edges.add((str(src), str(dst), edge_type))
    
    # Process each sample with LLM
    for i, sample_events in enumerate(sampled_edge_groups):
        try:
            prompt = build_prompt(sample_events)
            answer = call_vllm_chat(api_url, model, prompt, api_key, timeout)
            relationships = parse_edge_answer(answer, confidence_threshold)
            
            for rel in relationships:
                subject = str(rel["subject"])
                obj = str(rel["object"])
                confidence = rel["confidence_level"]
                
                # Check if nodes exist in graph
                if subject not in graph.nodes() or obj not in graph.nodes():
                    continue
                
                # Determine edge type based on existing edges or use a default
                # Try to infer edge type from context or use a common type
                edge_type = "EVENT_CONNECT"  # Default edge type
                
                # Check if this edge already exists
                edge_key = (subject, obj, edge_type)
                if edge_key not in existing_edges:
                    # Find a reasonable timestamp (use the latest timestamp from sample events)
                    max_time = max(e.get("timestamp_rec", 0) for e in sample_events) if sample_events else 0
                    
                    new_edges.append({
                        "src": subject,
                        "dst": obj,
                        "label": edge_type,
                        "time": max_time,
                        "event_uuid": f"augmented_{i}_{len(new_edges)}",
                        "confidence": confidence,
                    })
                    existing_edges.add(edge_key)
            
            log(f"Sample {i+1}/{len(sampled_edge_groups)}: Found {len(relationships)} relationships, added {len([e for e in new_edges if e.get('event_uuid', '').startswith(f'augmented_{i}_')])} new edges")
            
        except Exception as e:
            log(f"Error processing sample {i+1}: {e}")
            continue
    
    # Add new edges to graph
    if new_edges:
        log(f"Adding {len(new_edges)} new edges to graph...")
        for edge_data in new_edges:
            graph.add_edge(
                edge_data["src"],
                edge_data["dst"],
                event_uuid=edge_data["event_uuid"],
                time=edge_data["time"],
                label=edge_data["label"],
                y=0,
                augmented=True,  # Mark as augmented edge
                confidence=edge_data.get("confidence", 0.0),
            )
        log(f"Graph augmentation complete. Original edges: {len(events)}, New edges: {len(new_edges)}, Total edges: {graph.number_of_edges()}")
    else:
        log("No new edges to add after LLM processing")
    
    return graph


def perform_edge_augmentation(cfg, indexid2msg: Dict):
    """
    Perform edge augmentation on graphs for each day directory.
    For each day, randomly selects one graph, augments it with LLM, and saves it back.
    
    Args:
        cfg: Configuration object
        indexid2msg: Mapping from index_id to [node_type, label]
    """
    log("Starting edge augmentation process...")
    
    # Check if augmentation is enabled
    if not hasattr(cfg.preprocessing.build_graphs, 'use_edge_augmentation') or \
       not cfg.preprocessing.build_graphs.use_edge_augmentation:
        log("Edge augmentation is disabled, skipping...")
        return
    
    # Get days from config
    days = get_train_days_from_cfg(cfg)
    graphs_dir = cfg.preprocessing.build_graphs._graphs_dir
    
    for i,day in enumerate(days):
        day_dir = os.path.join(graphs_dir, f"graph_{day}")
        if not os.path.exists(day_dir):
            log(f"Day directory {day_dir} does not exist, skipping...")
            continue
        
        # Get all graph files in the day directory
        graph_files = [f for f in os.listdir(day_dir) if os.path.isfile(os.path.join(day_dir, f))]
        if not graph_files:
            log(f"No graph files found in {day_dir}, skipping...")
            continue
        
        # Randomly select one graph file
        selected_file = random.choice(graph_files)
        graph_path = os.path.join(day_dir, selected_file)
        
        log(f"Processing graph {i+1}/{len(days)}: {graph_path}")
        
        try:
            # Load graph
            graph = torch.load(graph_path)
            
            # Augment graph with LLM
            augmented_graph = augment_graph_with_llm(graph, cfg, indexid2msg)
            
            # Save augmented graph back (overwrite original or save with suffix)
            # Option: save with _augmented suffix to preserve original
            # For now, we'll overwrite the original
            torch.save(augmented_graph, graph_path)
            log(f"Saved augmented graph to {graph_path}")
            
        except Exception as e:
            log(f"Error processing graph {graph_path}: {e}")
            continue
    
    log("Edge augmentation process completed.")


def main(cfg):
    log_start(__file__)

    indexid2msg = compute_indexid2msg(cfg=cfg)

    gen_edge_fused_tw(indexid2msg=indexid2msg, cfg=cfg)

    # Perform edge augmentation if enabled
    perform_edge_augmentation(cfg, indexid2msg)

    split2nodes = compute_and_save_split2nodes(cfg)
    save_indexid2msg(indexid2msg, split2nodes, cfg)
