import argparse
import json
import os
import random
import re
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import requests

# Pre-handle NLTK data download to avoid hanging during import
# Check if punkt tokenizer data already exists, download only if missing
# This prevents the import of utils.py from blocking on nltk.download()
try:
    import nltk
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        # Data doesn't exist, try to download
        print("Downloading NLTK punkt data (this may take a moment if network is slow)...")
        try:
            nltk.download("punkt", quiet=True)
            print("NLTK punkt data downloaded successfully.")
        except Exception as e:
            print(f"Warning: Could not download NLTK punkt data: {e}")
            print("If the script fails, you may need to download NLTK data manually or check network connectivity.")
except ImportError:
    pass  # nltk not installed, will fail later if actually needed

# Reuse project configuration and DB connection helpers
from pidsmaker.config import get_runtime_required_args, get_yml_cfg
from pidsmaker.utils.utils import init_database_connection


# ========================== Prompts (as requested) ==========================
UNDERSTANDING_PROMPT = """
You will be provided with a time-ordered sequence of system log entries. Each entry is denoted as a system event in the format: subject,event_type,object. Your task is to perform a comprehensive analysis based on three distinct dimensions:
1. Temporal Analysis: Investigate the chronological order of events to identify sequential patterns between different events.
2. Contextual Analysis: Model the context by constructing a neighborhood graph centered on a subject or object.
3. Propagation Analysis: Track the propagation of system events from a subject or object to understand its evolutionary path."""

RELATIONSHIPS_TASK_DESCRIPTION_PROMPT = """
After the analysis, please provide potential causal relations between subjects or objects in descending order of confidence level (0-5). The output must be a json list: [{"subject": "", "object": "", "confidence level": %.2f}]""" 

NATURALNESS_TASK_DESCRIPTION_PROMPT = """
After the analysis, please assign scores to each of the three dimensions (1-5). The output must be a json format: {"temporal_score": %.2f, "contextual_score": %.2f, "propagation_score": %.2f}."""


# ========================== Types ==========================
EventRow = Tuple[str, str, str, str, str, str, int, int]
# (src_node, src_index_id, operation, dst_node, dst_index_id, event_uuid, timestamp_rec, _id)
EventTypes = {
    "EVENT_CONNECT": 1,
    "EVENT_EXECUTE": 2,
    "EVENT_OPEN": 3,
    "EVENT_READ": 4,
    "EVENT_RECVFROM": 5,
    "EVENT_RECVMSG": 6,
    "EVENT_SENDMSG": 7,
    "EVENT_SENDTO": 8,
    "EVENT_WRITE": 9,
    "EVENT_CLONE": 10,
}

# ========================== Utilities ==========================
def parse_iso_ts_to_ns(ts: str) -> int:
    """
    Parse an ISO timestamp ('YYYY-MM-DD HH:MM:SS') to an integer nanosecond value.
    The project schema uses BIGINT nanoseconds in event_table.timestamp_rec.
    """
    dt = datetime.strptime(ts, "%Y-%m-%d %H:%M:%S")
    return int(dt.timestamp() * 1_000_000_000)


def ensure_dir(path: str) -> None:
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


# ========================== Data access ==========================
def fetch_events(
    cfg,
    start_ns: Optional[int],
    end_ns: Optional[int],
    limit: Optional[int] = None,
    random_sample: bool = False,
) -> List[EventRow]:
    """
    Fetch events from Postgres event_table.
    If start_ns/end_ns are provided, filter within that interval and order by time.
    If random_sample=True (and no time window), randomly select a starting point and fetch consecutive events.
    This reduces the chance of isolated nodes by ensuring temporal continuity.
    If limit is provided, applies LIMIT at the end.
    """
    cur, _ = init_database_connection(cfg)

    where_clauses = []
    params: List[object] = []

    if start_ns is not None:
        where_clauses.append("timestamp_rec > %s")
        params.append(start_ns)
    if end_ns is not None:
        where_clauses.append("timestamp_rec < %s")
        params.append(end_ns)

    where_sql = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""
    
    # If random_sample is True and no time window, randomly select consecutive events
    if random_sample and not where_clauses and limit is not None and limit > 0:
        # Step 1: Get time range
        sql_range = f"""
            SELECT MIN(timestamp_rec) as min_ts, MAX(timestamp_rec) as max_ts, COUNT(*) as total_count
            FROM event_table;
        """
        cur.execute(sql_range)
        range_result = cur.fetchone()
        if not range_result or range_result[0] is None:
            return []
        
        min_ts, max_ts, total_count = range_result
        if total_count == 0:
            return []
        
        # Step 2: Randomly select a starting point
        # We want to ensure we can get 'limit' events from this point
        # So we randomly choose a timestamp from [min_ts, max_ts - some_buffer]
        # To be safe, we'll randomly select from events and use its timestamp as start
        sql_random_start = f"""
            SELECT timestamp_rec 
            FROM event_table 
            ORDER BY RANDOM() 
            LIMIT 1;
        """
        cur.execute(sql_random_start)
        start_ts_result = cur.fetchone()
        if not start_ts_result:
            return []
        random_start_ts = start_ts_result[0]
        
        # Step 3: Fetch consecutive events starting from the random timestamp
        sql = f"""
            SELECT src_node, src_index_id, operation, dst_node, dst_index_id, event_uuid, timestamp_rec, _id
            FROM event_table
            WHERE timestamp_rec >= %s
            ORDER BY timestamp_rec, event_uuid
            LIMIT %s;
        """
        cur.execute(sql, (random_start_ts, limit))
        rows = cur.fetchall()
        
        # Step 4: If we didn't get enough events, try to fill from before the start point
        if len(rows) < limit:
            remaining = limit - len(rows)
            # Get events before the start point, in reverse time order (most recent first)
            sql_before = f"""
                SELECT src_node, src_index_id, operation, dst_node, dst_index_id, event_uuid, timestamp_rec, _id
                FROM event_table
                WHERE timestamp_rec < %s
                ORDER BY timestamp_rec DESC, event_uuid DESC
                LIMIT %s;
            """
            cur.execute(sql_before, (random_start_ts, remaining))
            before_rows = cur.fetchall()
            # Reverse to maintain time order
            before_rows = list(reversed(before_rows))
            rows = list(before_rows) + list(rows)
        
        return rows[:limit]
    else:
        # Normal time-ordered query
        order_sql = "ORDER BY timestamp_rec, event_uuid"
        limit_sql = f" LIMIT {int(limit)}" if (limit is not None and limit > 0) else ""

        sql = f"""
            SELECT src_node, src_index_id, operation, dst_node, dst_index_id, event_uuid, timestamp_rec, _id
            FROM event_table
            {where_sql}
            {order_sql}
            {limit_sql};
        """
        cur.execute(sql, params if params else None)
        rows = cur.fetchall()
        return rows


# ========================== Graph + Random Walk ==========================
def build_bidirectional_graph_from_events(events: Sequence[EventRow]) -> Dict[str, Set[str]]:
    """
    Build an undirected/bidirectional adjacency set using subject=src_node and object=dst_node.
    """
    graph: Dict[str, Set[str]] = defaultdict(set)
    for (src_node, _, _, dst_node, _, _, _, _) in events:
        graph[src_node].add(dst_node)
        graph[dst_node].add(src_node)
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
        neighbors = [n for n in graph[current] if n not in visited]
        if not neighbors:
            break
        nxt = random.choice(neighbors)
        walk.append(nxt)
        visited.add(nxt)
        current = nxt

    return walk


def extract_relevant_edges_for_sequence(
    sequence_nodes: Sequence[str],
    events: Sequence[EventRow],
) -> List[Dict[str, object]]:
    """
    Filter events related to the sequence nodes.
    An event is included if at least one endpoint (src_node or dst_node) is in the sequence.
    This captures more context around the walk path, reducing isolated nodes.
    Duplicate edges (same subject, event_type, object) are deduplicated, keeping only the first occurrence.
    Return list of dict events preserving key attributes and in time order.
    """
    node_set = set(sequence_nodes)
    relevant = []
    seen_edges = set()  # Track (subject, event_type, object) tuples to deduplicate
    
    for (src_node, src_index_id, operation, dst_node, dst_index_id, event_uuid, timestamp_rec, _id) in events:
        # Include events where at least one endpoint is in the walk sequence
        # This provides more context and reduces isolation
        if src_node in node_set or dst_node in node_set:
            # Create a key for deduplication: (subject, event_type, object)
            edge_key = (src_node, operation, dst_node)
            
            # Only add if we haven't seen this exact edge before
            if edge_key not in seen_edges:
                seen_edges.add(edge_key)
                relevant.append(
                    {
                        "subject": src_node,
                        "event_type": operation,
                        "object": dst_node,
                        "event_uuid": event_uuid,
                        "timestamp_rec": timestamp_rec,
                        "src_index_id": src_index_id,
                        "dst_index_id": dst_index_id,
                        "_id": _id,
                    }
                )
    # events already time-ordered by query
    return relevant


def perform_sampling_from_events(
    events: Sequence[EventRow],
    max_walk_len: int,
    rng_seed: int,
) -> Tuple[List[List[Dict[str, object]]], int, int]:
    """
    Build graph, compute components, and perform a walk starting from each unvisited node.
    Returns:
      - list of edge lists (per-walk) in time order
      - num_start_nodes
      - num_nodes_total
    """
    if not events:
        return [], 0, 0

    random.seed(rng_seed)
    graph = build_bidirectional_graph_from_events(events)
    component_sizes = compute_connected_components(graph)
    all_nodes = list(graph.keys())

    visited_nodes: Set[str] = set()
    sampled_edge_groups: List[List[Dict[str, object]]] = []
    start_nodes_count = 0

    for start_node in all_nodes:
        if start_node in visited_nodes:
            continue
        start_nodes_count += 1
        walk_nodes = random_walk_unique_nodes(graph, component_sizes, start_node, max_walk_len)
        visited_nodes.update(walk_nodes)
        relevant_edges = extract_relevant_edges_for_sequence(walk_nodes, events)
        sampled_edge_groups.append(relevant_edges)

    return sampled_edge_groups, start_nodes_count, len(all_nodes)


# ========================== LLM calling ==========================
def format_events_for_prompt(events: Sequence[Dict[str, object]]) -> str:
    """
    Convert events list into prompt-friendly lines: 'subject,event_type,object'
    Using node UUIDs (subject/object) and string event types to match examples.
    """
    lines = []
    for e in events:
        subject = str(e["subject"])
        event_type = str(e["event_type"])
        obj = str(e["object"])
        lines.append(f"{subject},{event_type},{obj}")
    return "\n".join(lines)


def build_prompt(block_events: Sequence[Dict[str, object]], task: str) -> str:
    """
    Build the complete user prompt using the required prefixes and sampled events.
    task: 'relationships' or 'scores'
    """
    base = UNDERSTANDING_PROMPT.strip()
    if task == "relationships":
        suffix = RELATIONSHIPS_TASK_DESCRIPTION_PROMPT.strip()
    elif task == "scores":
        suffix = NATURALNESS_TASK_DESCRIPTION_PROMPT.strip()
    else:
        raise ValueError("task must be 'relationships' or 'scores'")
    events_text = format_events_for_prompt(block_events)
    return f"{base} {suffix}\n{events_text}"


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


def parse_edge_answer(
    answer: str,
    prompt: str,
    dataset_name: str,
    result_file_name: str,
) -> List[Dict[str, object]]:
    """
    Parse edge (relationships) answer directly from LLM response.
    Extracts JSON array with {"subject": "", "object": "", "confidence level": }.
    
    Returns:
        List of relationship dictionaries with metadata.
    """
    relationships = []
    json_data = extract_json_from_text(answer)
    
    if json_data and isinstance(json_data, list):
        for rel in json_data:
            if isinstance(rel, dict) and "subject" in rel and "object" in rel:
                rel_with_meta = {
                    "dataset": dataset_name,
                    "result_file": result_file_name,
                    "subject": rel.get("subject", ""),
                    "object": rel.get("object", ""),
                    "confidence_level": rel.get("confidence level", rel.get("confidence_level", 0.0)),
                }
                relationships.append(rel_with_meta)
    
    return relationships


def parse_score_answer(
    answer: str,
    prompt: str,
    dataset_name: str,
    result_file_name: str,
) -> Tuple[Optional[Dict[str, float]], Dict[str, int]]:
    """
    Parse score answer directly from LLM response.
    Extracts scores and event types from prompt.
    
    Returns:
        Tuple of (score_dict, event_type_counts):
        - score_dict: {"temporal_score": float, "contextual_score": float, "propagation_score": float} or None
        - event_type_counts: Dict mapping event_type -> occurrence count
    """
    # Extract scores from JSON response
    json_data = extract_json_from_text(answer)
    
    if not json_data or not isinstance(json_data, dict):
        return None, {}
    
    temporal_score = json_data.get("temporal_score", 0.0)
    contextual_score = json_data.get("contextual_score", 0.0)
    propagation_score = json_data.get("propagation_score", 0.0)
    
    score_dict = {
        "temporal_score": temporal_score,
        "contextual_score": contextual_score,
        "propagation_score": propagation_score,
    }
    
    # Extract event types from the prompt
    # Find all lines matching: subject,EVENT_TYPE,object
    event_type_pattern = r',([A-Z_]+),'
    event_types = re.findall(event_type_pattern, prompt)
    
    # Count occurrences of each event type
    event_type_counts: Dict[str, int] = defaultdict(int)
    for event_type in event_types:
        if event_type.startswith("EVENT_"):
            event_type_counts[event_type] += 1
    
    return score_dict, dict(event_type_counts)


def run_llm_over_samples(
    samples: Sequence[Sequence[Dict[str, object]]],
    task: str,
    api_url: str,
    model: str,
    out_dir: str,
    max_workers: int,
    api_key: Optional[str],
    request_timeout: int,
    dataset_name: Optional[str] = None,
    aggregated_edge_output: Optional[str] = None,
    aggregated_score_output: Optional[str] = None,
) -> None:
    """
    Run LLM over each sample block concurrently and save per-sample results.
    Output files named as 'result_{i}.txt' containing question and answer.
    Optionally, directly parse and aggregate results without saving to files first.
    
    Args:
        samples: List of sample event sequences to process
        task: 'relationships' or 'scores'
        api_url: LLM API endpoint
        model: Model name
        out_dir: Directory to save individual result files
        max_workers: Number of concurrent workers
        api_key: Optional API key
        request_timeout: Request timeout in seconds
        dataset_name: Optional dataset name for aggregated results
        aggregated_edge_output: Optional path to save aggregated edge results
        aggregated_score_output: Optional path to save aggregated score results
    """
    ensure_dir(out_dir)
    print(f"LLM run: {len(samples)} samples, writing to {out_dir}")
    
    # Storage for aggregated results
    all_relationships: List[Dict[str, object]] = []
    event_type_stats: Dict[str, Dict[str, float]] = defaultdict(lambda: {"total_weighted_score": 0.0, "total_weight": 0})
    file_details: List[Dict[str, object]] = []

    def do_one(i_block: int, block_events: Sequence[Dict[str, object]]) -> Tuple[int, str, str, Sequence[Dict[str, object]]]:
        prompt = build_prompt(block_events, task)
        answer = call_vllm_chat(api_url, model, prompt, api_key, request_timeout)
        return i_block, prompt, answer, block_events

    start_all = time.time()
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(do_one, i, block): i for i, block in enumerate(samples, start=1)}
        for fut in as_completed(futures):
            i = futures[fut]
            try:
                idx, prompt, answer, block_events = fut.result()
            except Exception as e:
                prompt = build_prompt(samples[i - 1], task)
                answer = f"[调用失败] {e}"
                block_events = samples[i - 1]
            
            # Save file in the same format as examples
            file_path = os.path.join(out_dir, f"result_{i}.txt")
            result_file_name = os.path.basename(file_path)
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(f"===== 问题 {i} =====\n")
                f.write(f"{prompt}\n\n")
                f.write("--- 回答 ---\n")
                f.write(f"{answer}\n")
            print(f"Wrote {file_path}")
            
            # Directly parse and aggregate results if enabled
            if dataset_name and not answer.startswith("[调用失败]"):
                if task == "relationships" and aggregated_edge_output is not None:
                    # Parse edge relationships
                    relationships = parse_edge_answer(answer, prompt, dataset_name, result_file_name)
                    all_relationships.extend(relationships)
                
                elif task == "scores" and aggregated_score_output is not None:
                    # Parse score results
                    score_dict, event_type_counts = parse_score_answer(answer, prompt, dataset_name, result_file_name)
                    if score_dict is not None:
                        temporal_score = score_dict["temporal_score"]
                        contextual_score = score_dict["contextual_score"]
                        propagation_score = score_dict["propagation_score"]
                        avg_score = (temporal_score + contextual_score + propagation_score) / 3.0
                        
                        # Update statistics for each event type
                        for event_type, count in event_type_counts.items():
                            event_type_stats[event_type]["total_weighted_score"] += avg_score * count
                            event_type_stats[event_type]["total_weight"] += count
                        
                        file_details.append({
                            "dataset": dataset_name,
                            "file": result_file_name,
                            "temporal_score": temporal_score,
                            "contextual_score": contextual_score,
                            "propagation_score": propagation_score,
                            "average_score": avg_score,
                            "event_types": event_type_counts,
                            "total_events": sum(event_type_counts.values()),
                        })
    
    print(f"LLM finished in {time.time() - start_all:.2f}s")
    
    # Save aggregated results
    if task == "relationships" and aggregated_edge_output is not None and all_relationships:
        ensure_dir(os.path.dirname(aggregated_edge_output) if os.path.dirname(aggregated_edge_output) else ".")
        with open(aggregated_edge_output, "w", encoding="utf-8") as f:
            json.dump(all_relationships, f, indent=2, ensure_ascii=False)
        print(f"\nAggregated edge results: {len(all_relationships)} relationships saved to {aggregated_edge_output}")
    
    elif task == "scores" and aggregated_score_output is not None and file_details:
        # Calculate weighted averages
        weighted_averages = {}
        for event_type, stats in event_type_stats.items():
            if stats["total_weight"] > 0:
                weighted_avg = stats["total_weighted_score"] / stats["total_weight"]
                weighted_averages[event_type] = {
                    "weighted_average_score": weighted_avg,
                    "total_occurrences": stats["total_weight"],
                    "files_containing": sum(1 for fd in file_details if event_type in fd.get("event_types", {})),
                }
        
        output_data = {
            "summary": {
                "datasets_processed": 1,
                "files_processed": len(file_details),
                "unique_event_types": len(weighted_averages),
            },
            "weighted_averages_by_event_type": dict(sorted(weighted_averages.items(), key=lambda x: x[1]["weighted_average_score"], reverse=True)),
            "file_details": file_details,
        }
        
        ensure_dir(os.path.dirname(aggregated_score_output) if os.path.dirname(aggregated_score_output) else ".")
        with open(aggregated_score_output, "w", encoding="utf-8") as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        print(f"\nAggregated score results: {len(file_details)} files processed, saved to {aggregated_score_output}")
        
        # Generate and save weights output
        generate_and_save_weights(weighted_averages, aggregated_score_output)


# ========================== Statistics and Analysis ==========================
def generate_and_save_weights(
    weighted_averages: Dict[str, Dict[str, Union[float, int]]],
    output_file: str,
) -> None:
    """
    Generate and save weights output in the specified format.
    
    Format:
    - Line 1: All event types (comma-separated)
    - Line 2: Corresponding scores (if event type has no score, use overall average)
    - Line 3: Scaled scores (normalized to range 1-2 to amplify differences)
    
    Args:
        weighted_averages: Dictionary mapping event_type -> {weighted_average_score, ...}
        output_file: Path to save weights output file (will replace .json extension with .weights.txt)
    """
    # Calculate overall average score for missing event types
    all_scores = [stats.get("weighted_average_score", 0.0) for stats in weighted_averages.values()]
    overall_avg = sum(all_scores) / len(all_scores) if all_scores else 0.0
    
    # Get scores for all supported event types in order
    event_type_names = list(EventTypes.keys())
    scores = []
    for event_type in event_type_names:
        if event_type in weighted_averages:
            scores.append(weighted_averages[event_type]["weighted_average_score"])
        else:
            scores.append(overall_avg)  # Use overall average if event type has no score
    
    # Normalize scores to range 1-2 to amplify differences
    min_score = min(scores)
    max_score = max(scores)
    
    if max_score == min_score:
        # All scores are the same, set all to 1.5
        scaled_scores = [1.5] * len(scores)
    else:
        # Scale to [1, 2] range: scaled = 1 + (score - min) / (max - min) * 1
        scaled_scores = [1.0 + (score - min_score) / (max_score - min_score) * 1.0 for score in scores]
    
    # Generate weights output file path
    weights_output_file = output_file.replace(".json", ".weights.txt")
    
    # Format output
    lines = [
        ", ".join(event_type_names) + "\n\n",
        ", ".join(f"{score:.6f}" for score in scores) + "\n\n",
        ", ".join(f"{scaled_score:.6f}" for scaled_score in scaled_scores) + "\n",
    ]
    
    # Save to file
    ensure_dir(os.path.dirname(weights_output_file) if os.path.dirname(weights_output_file) else ".")
    with open(weights_output_file, "w", encoding="utf-8") as f:
        f.writelines(lines)
    
    print(f"Weights output saved to: {weights_output_file}")


def extract_json_from_text(text: str) -> Optional[Union[dict, list]]:
    """
    Extract JSON object or array from text, handling markdown code blocks and plain JSON.
    Looks for JSON after '--- 回答 ---' or similar markers.
    Supports both single-line and multi-line JSON with proper brace/array bracket balancing.
    
    Returns:
        Parsed JSON data (dict or list), or None if extraction fails.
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
        # Check if it looks like JSON (starts with { or [)
        if json_str.startswith(('{', '[')):
            try:
                return json.loads(json_str)
            except json.JSONDecodeError:
                pass
    
    # Find content after "--- 回答 ---" marker
    answer_marker = "--- 回答 ---"
    answer_start = text.find(answer_marker)
    if answer_start >= 0:
        answer_section = text[answer_start + len(answer_marker):].strip()
    else:
        answer_section = text
    
    # Extract JSON object with balanced braces (handles multi-line JSON)
    # Find the first '{' and then balance braces to find the matching '}'
    brace_start = answer_section.find('{')
    if brace_start >= 0:
        brace_count = 0
        brace_end = -1
        for i in range(brace_start, len(answer_section)):
            if answer_section[i] == '{':
                brace_count += 1
            elif answer_section[i] == '}':
                brace_count -= 1
                if brace_count == 0:
                    brace_end = i + 1
                    break
        
        if brace_end > brace_start:
            json_str = answer_section[brace_start:brace_end].strip()
            try:
                parsed = json.loads(json_str)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass
    
    # Extract JSON array with balanced brackets
    bracket_start = answer_section.find('[')
    if bracket_start >= 0:
        bracket_count = 0
        bracket_end = -1
        for i in range(bracket_start, len(answer_section)):
            if answer_section[i] == '[':
                bracket_count += 1
            elif answer_section[i] == ']':
                bracket_count -= 1
                if bracket_count == 0:
                    bracket_end = i + 1
                    break
        
        if bracket_end > bracket_start:
            json_str = answer_section[bracket_start:bracket_end].strip()
            try:
                parsed = json.loads(json_str)
                if isinstance(parsed, list):
                    return parsed
            except json.JSONDecodeError:
                pass
    
    # Fallback: try simpler regex patterns for objects containing specific keys
    # This is less robust but can catch some edge cases
    json_obj_patterns = [
        r'\{[^{}]*(?:"temporal_score"|"contextual_score"|"propagation_score"|"subject"|"object"|"confidence level")[^{}]*\}',
    ]
    for pattern in json_obj_patterns:
        match = re.search(pattern, answer_section, re.DOTALL)
        if match:
            try:
                # Try to parse as-is
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                # Try to fix common issues like trailing commas
                fixed = re.sub(r',\s*}', '}', match.group(0))
                fixed = re.sub(r',\s*]', ']', fixed)
                try:
                    return json.loads(fixed)
                except json.JSONDecodeError:
                    pass
    
    # Last resort: try to find any JSON-like structure
    simple_array_match = re.search(r'\[[^\]]*\]', answer_section, re.DOTALL)
    if simple_array_match:
        try:
            return json.loads(simple_array_match.group(0))
        except json.JSONDecodeError:
            pass
    
    return None


def parse_edge_results(results_dir: str, output_file: str, dataset_name: Optional[str] = None) -> None:
    """
    Task 1: Parse all edge-prefix-results and extract confidence level relationships.
    Reads all result files from darpa-english-edge-prefix-results/runs/ under each dataset,
    extracts JSON arrays with {"subject": "", "object": "", "confidence level": },
    and saves all results to a single file.
    
    Args:
        results_dir: Root directory containing dataset folders (e.g., plugin/darpa-english-results)
        output_file: Path to save aggregated results
        dataset_name: Optional dataset name to filter (if None, processes all datasets)
    """
    results_dir_path = Path(results_dir)
    if not results_dir_path.exists():
        print(f"Results directory does not exist: {results_dir}")
        return
    
    all_relationships = []
    dataset_count = 0
    file_count = 0
    
    # Determine which dataset directories to process
    if dataset_name:
        # Process only the specified dataset (convert to lowercase to match directory names)
        dataset_dirs = [results_dir_path / dataset_name.lower()]
    else:
        # Process all dataset directories
        dataset_dirs = [d for d in sorted(results_dir_path.iterdir()) if d.is_dir()]
    
    # Iterate through each dataset folder
    for dataset_dir in dataset_dirs:
        if not dataset_dir.exists() or not dataset_dir.is_dir():
            if dataset_name:
                print(f"Error: Dataset directory not found: {dataset_dir}")
                return
            continue
        
        dataset_name_processed = dataset_dir.name
        edge_results_dir = dataset_dir / "darpa-english-edge-prefix-results" / "runs"
        
        if not edge_results_dir.exists():
            print(f"Warning: Edge results directory not found for {dataset_name_processed}: {edge_results_dir}")
            continue
        
        dataset_count += 1
        print(f"Processing dataset: {dataset_name_processed}")
        
        # Process all result_*.txt files
        for result_file in sorted(edge_results_dir.glob("result_*.txt")):
            try:
                with open(result_file, "r", encoding="utf-8") as f:
                    content = f.read()
                
                # Extract JSON array from the file
                json_data = extract_json_from_text(content)
                
                if json_data and isinstance(json_data, list):
                    # Add dataset and file info to each relationship
                    for rel in json_data:
                        if isinstance(rel, dict) and "subject" in rel and "object" in rel:
                            rel_with_meta = {
                                "dataset": dataset_name_processed,
                                "result_file": result_file.name,
                                "subject": rel.get("subject", ""),
                                "object": rel.get("object", ""),
                                "confidence_level": rel.get("confidence level", rel.get("confidence_level", 0.0)),
                            }
                            all_relationships.append(rel_with_meta)
                    file_count += 1
                else:
                    print(f"  Warning: Could not parse JSON from {result_file.name}")
                    
            except Exception as e:
                print(f"  Error processing {result_file.name}: {e}")
    
    # Save all relationships to output file
    ensure_dir(os.path.dirname(output_file) if os.path.dirname(output_file) else ".")
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(all_relationships, f, indent=2, ensure_ascii=False)
    
    print(f"\nEdge results summary:")
    print(f"  Datasets processed: {dataset_count}")
    print(f"  Files processed: {file_count}")
    print(f"  Total relationships: {len(all_relationships)}")
    print(f"  Saved to: {output_file}")


def parse_score_results(results_dir: str, output_file: str, dataset_name: Optional[str] = None) -> None:
    """
    Task 2: Parse all score-prefix-results and compute weighted averages by event type.
    For each result file:
    1. Extract the three scores (temporal_score, contextual_score, propagation_score)
    2. Calculate average score for that file
    3. Extract all event_type values from the prompt section
    4. For each event_type, compute weighted average (weight = occurrence count in file)
    
    Args:
        results_dir: Root directory containing dataset folders
        output_file: Path to save aggregated statistics
        dataset_name: Optional dataset name to filter (if None, processes all datasets)
    """
    results_dir_path = Path(results_dir)
    if not results_dir_path.exists():
        print(f"Results directory does not exist: {results_dir}")
        return
    
    # Statistics storage: event_type -> {total_weighted_score: float, total_weight: int}
    event_type_stats: Dict[str, Dict[str, float]] = defaultdict(lambda: {"total_weighted_score": 0.0, "total_weight": 0})
    dataset_count = 0
    file_count = 0
    file_details = []
    
    # Determine which dataset directories to process
    if dataset_name:
        # Process only the specified dataset (convert to lowercase to match directory names)
        dataset_dirs = [results_dir_path / dataset_name.lower()]
    else:
        # Process all dataset directories
        dataset_dirs = [d for d in sorted(results_dir_path.iterdir()) if d.is_dir()]
    
    # Iterate through each dataset folder
    for dataset_dir in dataset_dirs:
        if not dataset_dir.exists() or not dataset_dir.is_dir():
            if dataset_name:
                print(f"Error: Dataset directory not found: {dataset_dir}")
                return
            continue
        
        dataset_name_processed = dataset_dir.name
        score_results_dir = dataset_dir / "darpa-english-score-prefix-results" / "runs"
        
        if not score_results_dir.exists():
            print(f"Warning: Score results directory not found for {dataset_name_processed}: {score_results_dir}")
            continue
        
        dataset_count += 1
        print(f"Processing dataset: {dataset_name_processed}")
        
        # Process all result_*.txt files
        for result_file in sorted(score_results_dir.glob("result_*.txt")):
            try:
                with open(result_file, "r", encoding="utf-8") as f:
                    content = f.read()
                
                # Extract scores from JSON response
                json_data = extract_json_from_text(content)
                if not json_data or not isinstance(json_data, dict):
                    print(f"  Warning: Could not parse scores from {result_file.name}")
                    continue
                
                temporal_score = json_data.get("temporal_score", 0.0)
                contextual_score = json_data.get("contextual_score", 0.0)
                propagation_score = json_data.get("propagation_score", 0.0)
                
                # Calculate average score for this file
                avg_score = (temporal_score + contextual_score + propagation_score) / 3.0
                
                # Extract event types from the prompt section (before "--- 回答 ---")
                answer_section = content.find("--- 回答 ---")
                prompt_section = content[:answer_section] if answer_section >= 0 else content
                
                # Find all lines matching: subject,EVENT_TYPE,object
                event_type_pattern = r',([A-Z_]+),'
                event_types = re.findall(event_type_pattern, prompt_section)
                
                # Count occurrences of each event type in this file
                event_type_counts: Dict[str, int] = defaultdict(int)
                for event_type in event_types:
                    if event_type.startswith("EVENT_"):
                        event_type_counts[event_type] += 1
                
                # Update statistics for each event type
                for event_type, count in event_type_counts.items():
                    event_type_stats[event_type]["total_weighted_score"] += avg_score * count
                    event_type_stats[event_type]["total_weight"] += count
                
                file_details.append({
                    "dataset": dataset_name_processed,
                    "file": result_file.name,
                    "temporal_score": temporal_score,
                    "contextual_score": contextual_score,
                    "propagation_score": propagation_score,
                    "average_score": avg_score,
                    "event_types": dict(event_type_counts),
                    "total_events": sum(event_type_counts.values()),
                })
                
                file_count += 1
                
            except Exception as e:
                print(f"  Error processing {result_file.name}: {e}")
                import traceback
                traceback.print_exc()
    
    # Calculate weighted averages
    weighted_averages = {}
    for event_type, stats in event_type_stats.items():
        if stats["total_weight"] > 0:
            weighted_avg = stats["total_weighted_score"] / stats["total_weight"]
            weighted_averages[event_type] = {
                "weighted_average_score": weighted_avg,
                "total_occurrences": stats["total_weight"],
                "files_containing": sum(1 for fd in file_details if event_type in fd.get("event_types", {})),
            }
    
    # Prepare output structure
    output_data = {
        "summary": {
            "datasets_processed": dataset_count,
            "files_processed": file_count,
            "unique_event_types": len(weighted_averages),
        },
        "weighted_averages_by_event_type": dict(sorted(weighted_averages.items(), key=lambda x: x[1]["weighted_average_score"], reverse=True)),
        "file_details": file_details,
    }
    
    # Save to output file
    ensure_dir(os.path.dirname(output_file) if os.path.dirname(output_file) else ".")
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    print(f"\nScore results summary:")
    print(f"  Datasets processed: {dataset_count}")
    print(f"  Files processed: {file_count}")
    print(f"  Unique event types: {len(weighted_averages)}")
    print(f"  Saved to: {output_file}")
    
    # Generate and save weights output
    generate_and_save_weights(weighted_averages, output_file)
    
    # Print top event types by weighted average
    print(f"\nTop 10 event types by weighted average score:")
    sorted_types = sorted(weighted_averages.items(), key=lambda x: x[1]["weighted_average_score"], reverse=True)
    for i, (event_type, stats) in enumerate(sorted_types[:10], 1):
        print(f"  {i}. {event_type}: {stats['weighted_average_score']:.2f} (occurrences: {stats['total_occurrences']})")


# ========================== Orchestration (CLI) ==========================
def main() -> None:
    parser = argparse.ArgumentParser(description="Random sampling over system logs and LLM querying, or analyze results.")
    
    # Statistics mode (mutually exclusive with normal mode)
    parser.add_argument("--stats-mode", type=str, choices=["edge", "score", "both"], default=None,
                       help="Run statistics analysis mode: 'edge' for relationships, 'score' for scores, 'both' for both.")
    parser.add_argument("--results-dir", type=str, default="plugin/darpa-english-results",
                       help="Directory containing result files (default: plugin/darpa-english-results).")
    parser.add_argument("--edge-output", type=str, default=None,
                       help="Output file for edge results aggregation (default: auto-generated based on dataset).")
    parser.add_argument("--score-output", type=str, default=None,
                       help="Output file for score results aggregation (default: auto-generated based on dataset).")
    
    # Dataset/cfg selection via framework args (minimum necessary)
    parser.add_argument("--dataset", type=str, required=True, help="Dataset name (e.g., CADETS_E3). Required for both normal and stats modes.")
    parser.add_argument("--database-host", dest="database_host", type=str, default="postgres")
    parser.add_argument("--database-user", dest="database_user", type=str, default="postgres")
    parser.add_argument("--database-password", dest="database_password", type=str, default="postgres")
    parser.add_argument("--database-port", dest="database_port", type=int, default=5432)
    # Unused but required by framework arg schema
    parser.add_argument("model", nargs="?", default="velox")

    # Sampling controls
    parser.add_argument("--start", type=str, default=None, help="Start time 'YYYY-MM-DD HH:MM:SS'.")
    parser.add_argument("--end", type=str, default=None, help="End time 'YYYY-MM-DD HH:MM:SS'.")
    parser.add_argument("--limit", type=int, default=9000, help="Max events to load when no time window (default: 2000 random samples).")
    parser.add_argument("--max-walk-len", type=int, default=10, help="Max nodes in a walk.")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for sampling.")
    parser.add_argument("--samples-out", type=str, default="plugin/random-seq", help="Dir to write sampled sequences (JSONL).")
    parser.add_argument("--max-samples", type=int, default=100, help="Max number of samples to process with LLM (default: all samples).")

    # LLM controls
    parser.add_argument("--task", type=str, choices=["relationships", "scores"], default="relationships", help="Prompt type.")
    parser.add_argument("--llm-api-url", type=str, default=os.environ.get("VLLM_API_URL", "http://192.168.2.6:8000"))
    parser.add_argument("--llm-model", type=str, default=os.environ.get("VLLM_MODEL", "Qwen/Qwen3-30B-A3B-Instruct-2507"))
    parser.add_argument("--llm-api-key", type=str, default=os.environ.get("VLLM_API_KEY", None))
    parser.add_argument("--llm-workers", type=int, default=16)
    parser.add_argument("--llm-timeout", type=int, default=600)
    parser.add_argument("--immediate-aggregate", action="store_true",
                       help="If set, immediately parse and aggregate LLM results without saving to files first.")
    parser.add_argument("--aggregate-edge-output", type=str, default=None,
                       help="Path to save aggregated edge results during LLM run (requires --immediate-aggregate).")
    parser.add_argument("--aggregate-score-output", type=str, default=None,
                       help="Path to save aggregated score results during LLM run (requires --immediate-aggregate).")

    cli_args = parser.parse_args()
    
    # Statistics mode: parse and aggregate results
    if cli_args.stats_mode:
        # Convert dataset name to lowercase to match directory structure
        dataset_name_lower = cli_args.dataset.lower()
        
        # Auto-generate output file names based on dataset if not specified
        edge_output = cli_args.edge_output
        if edge_output is None:
            edge_output = os.path.join(cli_args.results_dir, f"{dataset_name_lower}-edge-results-aggregated.json")
        
        score_output = cli_args.score_output
        if score_output is None:
            score_output = os.path.join(cli_args.results_dir, f"{dataset_name_lower}-score-results-aggregated.json")
        
        if cli_args.stats_mode in ["edge", "both"]:
            print("=" * 60)
            print(f"Running edge results aggregation for dataset: {cli_args.dataset}")
            print("=" * 60)
            parse_edge_results(cli_args.results_dir, edge_output, dataset_name_lower)
        
        if cli_args.stats_mode in ["score", "both"]:
            print("\n" + "=" * 60)
            print(f"Running score results aggregation for dataset: {cli_args.dataset}")
            print("=" * 60)
            parse_score_results(cli_args.results_dir, score_output, dataset_name_lower)
        
        return
    
    # Build framework args minimally with (model, dataset), then inject DB creds
    fw_args, _ = get_runtime_required_args(
        return_unknown_args=True, args=[cli_args.model, cli_args.dataset]
    )
    # Inject DB params
    fw_args.__dict__["database_host"] = cli_args.database_host
    fw_args.__dict__["database_user"] = cli_args.database_user
    fw_args.__dict__["database_password"] = cli_args.database_password
    fw_args.__dict__["database_port"] = cli_args.database_port
    # Build full cfg using existing framework
    cfg = get_yml_cfg(fw_args)

    # Parse time window
    start_ns = parse_iso_ts_to_ns(cli_args.start) if cli_args.start else None
    end_ns = parse_iso_ts_to_ns(cli_args.end) if cli_args.end else None

    # Determine if we should use random sampling
    # Random sampling only when no time window is specified
    use_random_sample = (start_ns is None and end_ns is None)

    print("Fetching events from database...")
    if use_random_sample:
        print(f"Using random sampling to fetch {cli_args.limit} events...")
    events = fetch_events(
        cfg,
        start_ns=start_ns,
        end_ns=end_ns,
        limit=cli_args.limit,
        random_sample=use_random_sample,
    )
    print(f"Fetched {len(events)} events.")
    if not events:
        print("No events found. Nothing to do.")
        return

    # Perform sampling walks
    print("Building graph and performing random walks...")
    sampled_edge_groups, start_nodes_count, total_nodes = perform_sampling_from_events(
        events=events,
        max_walk_len=cli_args.max_walk_len,
        rng_seed=cli_args.seed,
    )
    print(f"Graph nodes: {total_nodes}; start nodes processed: {start_nodes_count}; samples: {len(sampled_edge_groups)}.")

    # Save sampled groups as JSONL (list per line)
    ensure_dir(cli_args.samples_out)
    samples_file = os.path.join(
        cli_args.samples_out,
        f"{cfg.dataset.name.lower()}_{cli_args.max_walk_len}.jsonl",
    )
    with open(samples_file, "w", encoding="utf-8") as f:
        for block in sampled_edge_groups:
            f.write(json.dumps(block, ensure_ascii=False) + "\n")
    print(f"Saved samples to: {samples_file}")

    # Limit samples for LLM processing if --max-samples is specified
    samples_for_llm = sampled_edge_groups
    if cli_args.max_samples is not None and cli_args.max_samples > 0:
        samples_for_llm = sampled_edge_groups[:cli_args.max_samples]
        print(f"Limiting LLM processing to first {len(samples_for_llm)} samples (out of {len(sampled_edge_groups)} total).")

    # LLM querying
    out_dir = os.path.join(
        cli_args.results_dir,
        cfg.dataset.name.lower(),
        cli_args.task.lower(),
    )
    
    # Determine aggregated output paths if immediate aggregation is enabled
    dataset_name_lower = cfg.dataset.name.lower()
    aggregated_edge_output = None
    aggregated_score_output = None
    
    if cli_args.immediate_aggregate:
        if cli_args.task == "relationships":
            aggregated_edge_output = cli_args.aggregate_edge_output
            if aggregated_edge_output is None:
                aggregated_edge_output = os.path.join(out_dir, f"{dataset_name_lower}-edge-results-aggregated.json")
        elif cli_args.task == "scores":
            aggregated_score_output = cli_args.aggregate_score_output
            if aggregated_score_output is None:
                aggregated_score_output = os.path.join(out_dir, f"{dataset_name_lower}-score-results-aggregated.json")
    
    run_llm_over_samples(
        samples=samples_for_llm,
        task=cli_args.task,
        api_url=cli_args.llm_api_url,
        model=cli_args.llm_model,
        out_dir=out_dir,
        max_workers=cli_args.llm_workers,
        api_key=cli_args.llm_api_key,
        request_timeout=cli_args.llm_timeout,
        dataset_name=dataset_name_lower if cli_args.immediate_aggregate else None,
        aggregated_edge_output=aggregated_edge_output,
        aggregated_score_output=aggregated_score_output,
    )


if __name__ == "__main__":
    main()