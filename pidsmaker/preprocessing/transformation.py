import os
import random
import json
import re
from collections import defaultdict, deque
from typing import Dict, List, Optional, Set, Union

import networkx as nx
import torch
import requests

from pidsmaker.config import (
    SYNTHETIC_ATTACKS,
    update_cfg_for_multi_dataset,
    get_train_days_from_cfg,
)
from pidsmaker.preprocessing.transformation_methods import (
    synthetic_attack_naive,
    transformation_dag,
    transformation_rcaid_pseudo_graph,
    transformation_undirected,
)
from pidsmaker.utils.utils import (
    copy_directory,
    get_all_files_from_folders,
    get_indexid2msg,
    get_multi_datasets,
    get_node_to_path_and_type,
    load_graphs_for_days,
    log_start,
    log_tqdm,
    set_seed,
)
import logging

logger = logging.getLogger(__name__)

def no_transformation(base_dir, dst_dir):
    # If no transformation is used, we copy all original graphs to the transformation task path
    logger.info(f"No transformation is used, copying all original graphs to the transformation task path from {base_dir} to {dst_dir}")
    copy_directory(base_dir, dst_dir)


def add_synthetic_attacks(base_dir, dst_dir, cfg, method):
    base_dir = cfg.preprocessing.build_graphs._graphs_dir
    train_graphs = load_graphs_for_days(base_dir, cfg.dataset.train_files)
    val_graphs = load_graphs_for_days(base_dir, cfg.dataset.val_files)

    processed_graphs = apply_synthetic_attacks(train_graphs, val_graphs, cfg, method)

    test_graphs = load_graphs_for_days(base_dir, cfg.dataset.test_files)
    graphs = [*processed_graphs, *test_graphs]

    os.makedirs(dst_dir, exist_ok=True)

    i = 0
    days = [*cfg.dataset.train_files, *cfg.dataset.val_files, *cfg.dataset.test_files]
    for day in log_tqdm(days, desc="Saving graphs to disk"):
        sorted_paths = get_all_files_from_folders(base_dir, [day])
        for path in sorted_paths:
            graph = graphs[i]
            i += 1

            file_name = path.split("/")[-1]
            dst_path = os.path.join(dst_dir, day)
            os.makedirs(dst_path, exist_ok=True)
            torch.save(graph, os.path.join(dst_path, file_name))


def apply_synthetic_attacks(train_graphs, val_graphs, cfg, method):
    if method == "synthetic_attack_naive":
        return synthetic_attack_naive.main(train_graphs, val_graphs, cfg)

    raise ValueError(f"Invalid attack generation method {method}")


def add_graph_transformation(base_dir, dst_dir, cfg, methods):
    os.makedirs(dst_dir, exist_ok=True)

    days = [*cfg.dataset.train_files, *cfg.dataset.val_files, *cfg.dataset.test_files]
    for day in log_tqdm(days, desc="Transforming"):
        sorted_paths = get_all_files_from_folders(base_dir, [day])
        for path in log_tqdm(sorted_paths, desc=f"Transforming Graphs of Day {day}"):
            graph = torch.load(path)

            # Apply all transformations to a single graph
            graph = apply_graph_transformations(graph, methods, cfg)
            file_name = path.split("/")[-1]
            dst_path = os.path.join(dst_dir, day)
            os.makedirs(dst_path, exist_ok=True)
            torch.save(graph, os.path.join(dst_path, file_name))


def apply_graph_transformations(graph, methods: List[str], cfg) -> Union[nx.DiGraph, nx.MultiDiGraph]:
    for method in methods:
        if method == "none":
            pass
        elif method == "rcaid_pseudo_graph":
            graph = transformation_rcaid_pseudo_graph.main(graph, cfg)
        elif method == "undirected":
            graph = transformation_undirected.main(graph)
        elif method == "dag":
            graph = transformation_dag.main(graph)
        else:
            raise ValueError(f"Unrecognized transformation method: {method}")

    return graph


# ========================== Edge Augmentation Functions ==========================

# R-CAID 专用配置
PSEUDO_ROOT_HASH = "00000"
PSEUDO_EDGE_TYPE = "UNKNOWN"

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
        neighbors = [n for n in graph[current]]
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


def augment_graph_with_rcaid(
    graph: nx.MultiDiGraph,
    cfg,
    indexid2msg: Dict,
) -> nx.MultiDiGraph:
    """
    Augment a graph with new edges using RCAID method.
    Identifies root cause candidate nodes (nodes whose first edge by time is an outgoing edge)
    and adds edges from each root cause node to all its descendants.
    
    Args:
        graph: Original NetworkX MultiDiGraph
        cfg: Configuration object
        indexid2msg: Mapping from index_id to [node_type, label]
        
    Returns:
        Augmented graph with new edges added
    """
    logger.info("Starting RCAID-based edge augmentation...")
    
    # Get pruning threshold from config, default to 1000 if not specified
    # This prevents adding too many edges when a root node has excessive descendants
    max_descendants_threshold = 1000
    if hasattr(cfg.preprocessing.build_graphs, 'rcaid_max_descendants'):
        max_descendants_threshold = cfg.preprocessing.build_graphs.rcaid_max_descendants
    elif hasattr(cfg.preprocessing.transformation, 'rcaid_max_descendants'):
        max_descendants_threshold = cfg.preprocessing.transformation.rcaid_max_descendants
    
    logger.debug(f"RCAID pruning threshold: {max_descendants_threshold} descendants per root node")
    
    # Extract events from graph
    events = extract_events_from_graph(graph)
    if not events:
        logger.debug("No events found in graph, skipping RCAID augmentation")
        return graph
    logger.debug(f"Stats of events: {len(events)} events")
    # Track existing edges to avoid duplicates
    existing_edges = set()
    for src, dst in graph.edges(data=False):
        existing_edges.add((str(src), str(dst)))
    
    logger.debug(f"Total existing edges in graph: {len(existing_edges)}")
    
    # Identify root cause candidate nodes: nodes whose first edge (by time) is an outgoing edge
    # For each node, collect all edges connected to it, sort by time, and check if the first edge is outgoing
    root_candidates = set()
    node_edges = defaultdict(list)  # node -> list of (timestamp, is_outgoing)
    
    # Collect all edges for each node
    for event in events:
        subject = str(event["subject"])
        obj = str(event["object"])
        timestamp = event.get("timestamp_rec", 0) 
        # Add as outgoing edge for subject
        node_edges[subject].append((timestamp, True))
        # Add as incoming edge for object
        node_edges[obj].append((timestamp, False))
    
    # For each node, sort edges by time and check if first edge is outgoing
    for node, edge_list in node_edges.items():
        if not edge_list:
            continue
        # Sort by timestamp
        edge_list.sort(key=lambda x: x[0])
        # Check if the first edge (earliest in time) is an outgoing edge
        if edge_list[0][1]:
            root_candidates.add(node)
    
    logger.debug(f"Found {len(root_candidates)} root cause candidate nodes (nodes whose first edge by time is outgoing)")
    if len(root_candidates) > 0:
        logger.debug(f"Root candidates (first 10): {list(root_candidates)[:10]}")
    
    if not root_candidates:
        logger.debug("No root candidates found, skipping RCAID augmentation")
        return graph
    
    
    # Step 1: First, find all descendants for all root nodes (based on original graph structure)
    # This ensures we don't add edges during traversal that would affect subsequent traversals
    root_to_descendants = {}  # root_node -> set of descendants
    
    for root_node in root_candidates:
        # Skip if root node doesn't exist in graph
        if root_node not in graph.nodes():
            continue
        
        # Find all descendants of the root node using BFS
        # Descendants are all nodes reachable from root_node via directed paths
        # Important: Use original graph structure, don't modify graph during traversal
        descendants = set()
        visited = set()
        queue = deque([root_node])
        visited.add(root_node)
        
        while queue:
            current = queue.popleft()
            # Get all successors (nodes reachable via outgoing edges)
            # Use original graph structure only
            for successor in graph.successors(current):
                if successor not in visited:
                    visited.add(successor)
                    descendants.add(successor)
                    queue.append(successor)
        
        root_to_descendants[root_node] = descendants
        logger.debug(f"Root node {root_node} has {len(descendants)} descendants")
    
    # Step 2: After all traversals are complete, collect all edges to be added
    # Apply pruning: skip root nodes with too many descendants
    new_edges = []
    skipped_edges_count = 0
    pruned_root_count = 0
    pruned_edges_count = 0
    
    for root_node, descendants in root_to_descendants.items():
        # Pruning: skip root nodes with excessive descendants
        if len(descendants) > max_descendants_threshold:
            pruned_root_count += 1
            pruned_edges_count += len(descendants)
            logger.debug(f"Pruned root node {root_node} with {len(descendants)} descendants (threshold: {max_descendants_threshold})")
            continue
        
        # Create edges from root_node to each descendant
        for descendant in descendants:
            # Check if edge already exists
            edge_key = (root_node, descendant)
            
            if edge_key not in existing_edges:
                # Use timestamp 0 to ensure it comes before all other events
                new_edges.append({
                    "src": root_node,
                    "dst": descendant,
                    "time": 0,
                    "event_uuid": f"rcaid_pseudo_{root_node}_{descendant}",
                })
                existing_edges.add(edge_key)
            else:
                skipped_edges_count += 1
    
    logger.debug(f"New edges to be added by RCAID: {len(new_edges)}")
    if pruned_root_count > 0:
        logger.debug(f"Pruned {pruned_root_count} root nodes with excessive descendants (> {max_descendants_threshold}), "
                   f"avoided adding {pruned_edges_count} edges")
    if skipped_edges_count > 0:
        logger.debug(f"Skipped {skipped_edges_count} edges because they already exist in the graph")
    
    # Add new edges to graph
    if new_edges:
        logger.debug(f"Adding {len(new_edges)} new pseudo-edges using RCAID method...")
        for edge_data in new_edges:
            graph.add_edge(
                edge_data["src"],
                edge_data["dst"],
                event_uuid=edge_data["event_uuid"],
                time=edge_data["time"],
                y=0,
                augmented=True,  # Mark as augmented edge
                rcaid=True,  # Mark as RCAID edge
            )
        logger.debug(f"RCAID augmentation complete. Original edges: {len(events)}, New edges: {len(new_edges)}, Total edges: {graph.number_of_edges()}")
    else:
        logger.debug("No new edges to add after RCAID processing")
    
    return graph


def augment_graph_with_unit_merge(
    graph: nx.MultiDiGraph,
    cfg
) -> nx.MultiDiGraph:
    """
    Augment a graph by merging nodes connected by self-loop edges.
    When an edge connects two nodes with the same path attribute,
    the edge is removed, all edges from/to the source node are redirected to the destination node,
    and the source node is deleted.
    
    Args:
        graph: Original NetworkX MultiDiGraph
        cfg: Configuration object
        indexid2msg: Mapping from index_id to [node_type, label]
        
    Returns:
        Augmented graph with merged nodes
    """
    logger.info("Starting unit merge augmentation...")
    
    # Get node path information from database
    # This provides path for subject/file nodes and remote_ip info for netflow nodes
    node_to_path_type = get_node_to_path_and_type(cfg)
    
    # Convert keys to string to match graph node IDs (which may be strings)
    # Also handle case where keys might be integers
    node_to_path_type_str = {}
    for key, value in node_to_path_type.items():
        node_to_path_type_str[str(key)] = value
    
    logger.info(f"Loaded {len(node_to_path_type_str)} nodes from node_to_path_type")
    if len(node_to_path_type_str) == 0:
        logger.warning("node_to_path_type is empty! Path comparison will not work.")

    # Find all self-loop edges
    # Compare nodes by different attributes based on node type:
    # - subject/file: compare path attribute
    # - netflow: compare remote_ip attribute
    edges_to_process = []
    for src, dst, edge_data in graph.edges(data=True):
        # First check: node types must be the same
        src_node_type = graph.nodes[src].get("node_type", None)
        dst_node_type = graph.nodes[dst].get("node_type", None)
        
        if src_node_type is None or dst_node_type is None :
            continue
        
        # Convert node IDs to string for lookup
        src_id = str(src)
        dst_id = str(dst)
        src_path = node_to_path_type_str.get(src_id, {}).get("path", None)
        dst_path = node_to_path_type_str.get(dst_id, {}).get("path", None)
        if src_path is not None and dst_path is not None and src_path == dst_path:
            edges_to_process.append((src, dst, edge_data))
    
    logger.info(f"Found {len(edges_to_process)} self-loop edges to process")
    
    if not edges_to_process:
        logger.info("No self-loop EVENT_UNIT edges found, skipping unit merge augmentation")
        return graph
    
    # Process each self-loop edge
    nodes_to_remove = set()
    edges_removed = 0
    edges_redirected = 0
    
    for src, dst, edge_data in edges_to_process:
        # Skip if dst node is already marked for removal
        if dst in nodes_to_remove:
            continue
            
        # Remove the self-loop edge
        if graph.has_edge(src, dst):
            graph.remove_edge(src, dst)
            edges_removed += 1
        
        # Collect all edges connected to dst node
        # Outgoing edges from dst (store neighbor, key, and attributes)
        outgoing_edges = []
        for neighbor in list(graph.successors(dst)):
            for key in list(graph[dst][neighbor].keys()):
                edge_attrs = graph[dst][neighbor][key].copy()
                outgoing_edges.append((neighbor, key, edge_attrs))
        
        # Incoming edges to dst (store neighbor, key, and attributes)
        incoming_edges = []
        for neighbor in list(graph.predecessors(dst)):
            for key in list(graph[neighbor][dst].keys()):
                edge_attrs = graph[neighbor][dst][key].copy()
                incoming_edges.append((neighbor, key, edge_attrs))
        
        # Redirect outgoing edges: dst -> other becomes src -> other
        for neighbor, key, edge_attrs in outgoing_edges:
            if neighbor != src:  # Avoid creating self-loops
                # Remove old edge using key
                if graph.has_edge(dst, neighbor, key):
                    graph.remove_edge(dst, neighbor, key)
                # Add new edge from dst to neighbor
                graph.add_edge(src, neighbor, **edge_attrs)
                edges_redirected += 1
        
        # Redirect incoming edges: other -> src becomes other -> dst
        for neighbor, key, edge_attrs in incoming_edges:
            if neighbor != src:  # Avoid creating self-loops
                # Remove old edge using key
                if graph.has_edge(neighbor, dst, key):
                    graph.remove_edge(neighbor, dst, key)
                # Add new edge from neighbor to dst
                graph.add_edge(neighbor, src, **edge_attrs)
                edges_redirected += 1
        
        # Mark src node for removal
        nodes_to_remove.add(dst)
    
    # Remove all marked nodes
    for node in nodes_to_remove:
        if node in graph.nodes():
            graph.remove_node(node)
    
    logger.info(f"Unit merge augmentation complete:")
    logger.info(f"  - Removed {edges_removed} self-loop EVENT_UNIT edges")
    logger.info(f"  - Redirected {edges_redirected} edges")
    logger.info(f"  - Removed {len(nodes_to_remove)} nodes")
    logger.info(f"  - Final graph: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges")
    
    return graph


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
    # Check both transformation and build_graphs config for backward compatibility
    if hasattr(cfg.preprocessing.transformation, 'edge_augmentation'):
        aug_cfg = cfg.preprocessing.transformation.edge_augmentation
        api_url = aug_cfg.llm_api_url
        model = aug_cfg.llm_model
        api_key = getattr(aug_cfg, 'llm_api_key', None)
        if api_key is None or (isinstance(api_key, str) and api_key.lower() == 'null'):
            api_key = None
        timeout = aug_cfg.llm_timeout
        max_walk_len = aug_cfg.max_walk_len
        max_samples = aug_cfg.max_samples
        confidence_threshold = aug_cfg.confidence_threshold
    elif hasattr(cfg.preprocessing.build_graphs, 'edge_augmentation'):
        # Backward compatibility: check build_graphs config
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
    else:
        logger.info("Edge augmentation config not found, using default values")
        # Use default values if config is missing
        api_url = "http://192.168.2.6:8000"
        model = "Qwen/Qwen3-30B-A3B-Instruct-2507"
        api_key = None
        timeout = 600
        max_walk_len = 10
        max_samples = 5
        confidence_threshold = 3.0
    
    # Extract events from graph
    events = extract_events_from_graph(graph)
    if not events:
        logger.info("No events found in graph, skipping augmentation")
        return graph
    
    # Perform sampling to get event sequences
    logger.info(f"Performing random walk sampling on {len(events)} events...")
    sampled_edge_groups = perform_sampling_from_events(events, max_walk_len, rng_seed=42)
    
    # Limit samples
    if max_samples > 0:
        sampled_edge_groups = sampled_edge_groups[:max_samples]
    
    logger.info(f"Processing {len(sampled_edge_groups)} samples with LLM...")
    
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
                    timestamps: List[int] = [int(e.get("timestamp_rec", 0)) for e in sample_events]
                    max_time = max(timestamps) if timestamps else 0
                    
                    new_edges.append({
                        "src": subject,
                        "dst": obj,
                        "label": edge_type,
                        "time": max_time,
                        "event_uuid": f"augmented_{i}_{len(new_edges)}",
                        "confidence": confidence,
                    })
                    existing_edges.add(edge_key)
            
            logger.info(f"Sample {i+1}/{len(sampled_edge_groups)}: Found {len(relationships)} relationships, added {len([e for e in new_edges if e.get('event_uuid', '').startswith(f'augmented_{i}_')])} new edges")
            
        except Exception as e:
            logger.info(f"Error processing sample {i+1}: {e}")
            continue
    
    # Add new edges to graph
    if new_edges:
        logger.info(f"Adding {len(new_edges)} new edges to graph...")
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
        logger.info(f"Graph augmentation complete. Original edges: {len(events)}, New edges: {len(new_edges)}, Total edges: {graph.number_of_edges()}")
    else:
        logger.info("No new edges to add after LLM processing")
    
    return graph


def perform_edge_augmentation(cfg):
    """
    Perform edge augmentation on graphs in the transformation directory.
    Supports LLM-based, RCAID-based, and unit merge augmentation methods.
    For each day, randomly selects one graph, augments it, and saves it back.
    
    Args:
        cfg: Configuration object
    """
    logger.info("Starting edge augmentation process...")
    
    # Check which augmentation method is enabled
    # Check transformation config first, then build_graphs for backward compatibility
    use_llm_augmentation = False
    use_rcaid_augmentation = False
    use_unit_merge_augmentation = False
    
    if hasattr(cfg.preprocessing.transformation, 'use_edge_augmentation'):
        use_llm_augmentation = cfg.preprocessing.transformation.use_edge_augmentation
    elif hasattr(cfg.preprocessing.build_graphs, 'use_edge_augmentation'):
        use_llm_augmentation = cfg.preprocessing.build_graphs.use_edge_augmentation
    
    if hasattr(cfg.preprocessing.transformation, 'use_rcaid_augmentation'):
        use_rcaid_augmentation = cfg.preprocessing.transformation.use_rcaid_augmentation
    elif hasattr(cfg.preprocessing.build_graphs, 'use_rcaid_augmentation'):
        use_rcaid_augmentation = cfg.preprocessing.build_graphs.use_rcaid_augmentation
    
    if hasattr(cfg.preprocessing.transformation, 'use_unit_merge_augmentation'):
        use_unit_merge_augmentation = cfg.preprocessing.transformation.use_unit_merge_augmentation
    elif hasattr(cfg.preprocessing.build_graphs, 'use_unit_merge_augmentation'):
        use_unit_merge_augmentation = cfg.preprocessing.build_graphs.use_unit_merge_augmentation
    
    if not use_llm_augmentation and not use_rcaid_augmentation and not use_unit_merge_augmentation:
        logger.info("Edge augmentation is disabled, skipping...")
        return
    logger.info(f"Edge augmentation type is: LLM - {use_llm_augmentation}, RCAID - {use_rcaid_augmentation}, Unit Merge - {use_unit_merge_augmentation}") 
    # Load indexid2msg from disk (computed in build_graphs stage)
    try:
        indexid2msg = get_indexid2msg(cfg)
        logger.info(f"Indexid2msg loaded successfully")
    except Exception as e:
        logger.warning(f"Failed to load indexid2msg: {e}. Edge augmentation may not work correctly.")
        return
    
    # Get days from config
    days = get_train_days_from_cfg(cfg)
    logger.info(f"Training days: {days}")
    # Use transformation directory instead of build_graphs directory
    graphs_dir = cfg.preprocessing.transformation._graphs_dir
    num_augmented_edges = 0
    logger.info(f"Train Graphs directory: {graphs_dir}")
    for i, day in enumerate(days):
        day_dir = os.path.join(graphs_dir, f"graph_{day}")
        if not os.path.exists(day_dir):
            logger.info(f"#### Day directory {day_dir} does not exist, skipping...")
            continue
        logger.info(f"#### Day directory {day_dir} exists, processing...")
        # Get all graph files in the day directory
        graph_files = [f for f in os.listdir(day_dir) if os.path.isfile(os.path.join(day_dir, f))]
        if not graph_files:
            logger.info(f"No graph files found in {day_dir}, skipping...")
            continue
        logger.info(f"#### Graph files found in {day_dir}: number of files {len(graph_files)}")
        # Apply RCAID augmentation to all graphs if enabled
        day_add_edges = 0

        if use_rcaid_augmentation:
            logger.info(f"Applying RCAID augmentation to all graphs in day {i+1}/{len(days)}: {day_dir}")
            for graph_file_idx, graph_file in enumerate(graph_files):
                logger.info(f"Applying RCAID augmentation to graph {graph_file_idx+1}/{len(graph_files)}: {graph_file}")
                graph_path = os.path.join(day_dir, graph_file)
                try:
                    # Load graph
                    graph = torch.load(graph_path)
                    original_edge_count = graph.number_of_edges()
                    logger.debug(f"Stats of graph: {graph.number_of_nodes()} nodes, {original_edge_count} edges")
                    
                    # Apply RCAID augmentation (modifies graph in-place, but returns the same graph)
                    augmented_graph = augment_graph_with_rcaid(graph, cfg, indexid2msg)
                    new_edge_count = augmented_graph.number_of_edges()
                    edges_added = new_edge_count - original_edge_count
                    day_add_edges += edges_added
                    
                    logger.debug(f"Added {edges_added} edges to this graph (total for day: {day_add_edges})")
                    # Save augmented graph back
                    torch.save(augmented_graph, graph_path)
                    logger.debug(f"Saved RCAID-augmented graph to {graph_path}")
                except Exception as e:
                    logger.error(f"Error processing graph {graph_path} for RCAID augmentation: {e}")
                    continue
            logger.info(f"Number of augmented edges in day # {i+1}/{len(days)}: {day_add_edges}")
            num_augmented_edges += day_add_edges
        
        # Apply unit merge augmentation to all graphs if enabled
        if use_unit_merge_augmentation:
            logger.info(f"Applying unit merge augmentation to all graphs in day {i+1}/{len(days)}: {day_dir}")
            for graph_file in graph_files:
                graph_path = os.path.join(day_dir, graph_file)
                try:
                    # Load graph
                    graph = torch.load(graph_path)
                    original_edge_count = graph.number_of_edges()
                    original_node_count = graph.number_of_nodes()
                    logger.debug(f"Stats of graph: {original_node_count} nodes, {original_edge_count} edges")
                    
                    # Apply unit merge augmentation (modifies graph in-place)
                    augmented_graph = augment_graph_with_unit_merge(graph, cfg)
                    new_edge_count = augmented_graph.number_of_edges()
                    edges_added = new_edge_count - original_edge_count
                    day_add_edges += edges_added
                    
                    logger.debug(f"Edge change: {edges_added} (total for day: {day_add_edges})")
                    
                    # Save augmented graph back
                    torch.save(augmented_graph, graph_path)
                    logger.debug(f"Saved unit merge-augmented graph to {graph_path}")
                    
                except Exception as e:
                    logger.error(f"Error processing graph {graph_path} for unit merge augmentation: {e}")
                    continue
            
            logger.info(f"Number of augmented edges in day # {i+1}/{len(days)}: {day_add_edges}")
            num_augmented_edges += day_add_edges
        # Apply LLM augmentation to a randomly selected graph if enabled
        if use_llm_augmentation:
            # Randomly select one graph file for LLM augmentation
            selected_file = random.choice(graph_files)
            graph_path = os.path.join(day_dir, selected_file)
            
            logger.info(f"Applying LLM augmentation to randomly selected graph {i+1}/{len(days)}: {graph_path}")
            
            try:
                # Load graph
                graph = torch.load(graph_path)
                
                # Apply LLM augmentation
                graph = augment_graph_with_llm(graph, cfg, indexid2msg)
                
                # Save augmented graph back
                torch.save(graph, graph_path)
                logger.info(f"Saved LLM-augmented graph to {graph_path}")
                
            except Exception as e:
                logger.info(f"Error processing graph {graph_path} for LLM augmentation: {e}")
                continue
    
    logger.info("Edge augmentation process completed.")
    logger.info(f"Number of augmented edges: {num_augmented_edges}")

def main_from_config(cfg):
    methods = cfg.preprocessing.transformation.used_methods
    methods = list(map(lambda x: x.strip(), methods.split(",")))
    logger.info(f"Methods: {methods}")
    base_dir = cfg.preprocessing.build_graphs._graphs_dir
    dst_dir = cfg.preprocessing.transformation._graphs_dir
    logger.info(f"Base directory: {base_dir}")
    logger.info(f"Destination directory: {dst_dir}")
    if len(methods) == 1 and methods[0] == "none":
        no_transformation(base_dir, dst_dir)
        logger.info("No transformation, exiting...")
    elif len(methods) == 1 and methods[0] in SYNTHETIC_ATTACKS.keys():
        add_synthetic_attacks(base_dir, dst_dir, cfg, methods[0])
        logger.info("Synthetic attack, exiting...")
    else:
        add_graph_transformation(base_dir, dst_dir, cfg, methods)
        logger.info("Graph transformation, exiting...")
    # Perform edge augmentation after transformation (if enabled)
    perform_edge_augmentation(cfg)


def main(cfg):
    set_seed(cfg)
    log_start(__file__)

    multi_datasets = get_multi_datasets(cfg)
    logger.info(f"Multi-datasets: {multi_datasets}")
    if "none" in multi_datasets:
        logger.info("No multi-datasets, running single dataset mode")
        main_from_config(cfg)

    # Multi-dataset mode
    else:
        logger.info("Running multi-datasets mode")
        for dataset in multi_datasets:
            updated_cfg, should_restart = update_cfg_for_multi_dataset(cfg, dataset)

            if should_restart["transformation"]:
                main_from_config(updated_cfg)
