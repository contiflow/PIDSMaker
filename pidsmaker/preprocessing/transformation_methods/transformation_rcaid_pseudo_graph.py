from typing import Union, List, Tuple
import logging
import networkx as nx
import numpy as np

logger = logging.getLogger(__name__)


def identify_root_nodes(G):
    """
    Identify root nodes: If the earliest outgoing edge time of a node is earlier than its earliest incoming edge time, then it is a root node.

    Optimized algorithm:
    1. Sort all edges by time.
    2. Traverse edges in chronological order, tracking the first occurrence of each node.
    3. If a node appears as a source (src) for the first time, add it to root_nodes.
    4. If a node appears as a destination (dst) for the first time, mark it as seen but do not add it to root_nodes.

    This avoids repeated traversal of all in-edges and out-edges for each node.
    """
    root_nodes = set()
    
    # Collect all edges and sort them by timestamp
    all_edges = []
    for u, v, data in G.edges(data=True):
        time = data.get("time", 0)
        all_edges.append((time, u, v))
    
    # Sort edges by time
    all_edges.sort(key=lambda x: x[0])
    
    # Track whether each node has already appeared
    seen_nodes = set()
    
    # Traverse all edges in chronological order
    for time, src, dst in all_edges:
        # If the source node appears for the first time (as src), add it to root_nodes
        if src not in seen_nodes:
            root_nodes.add(src)
            seen_nodes.add(src)
        
        # If the destination node appears for the first time (as dst), mark it as seen but do not add to root_nodes
        if dst not in seen_nodes:
            seen_nodes.add(dst)
    
    return root_nodes


def create_pseudo_graph(G, root_nodes):
    """
    Create a pseudo-graph G' based on the original graph G.
    Each pseudo-root retains the initial feature vector of the original root node,
    and outgoing edges are added from pseudo-roots to their descendants.

    Args:
        G (nx.DiGraph): Original directed graph with nodes and features.

    Returns:
        nx.DiGraph: Pseudo-graph with pseudo-root nodes and directed edges to descendants.
    """
    pseudo_graph = nx.DiGraph()

    # Step 1: Add all original nodes and edges to the pseudo-graph
    for node, attr in G.nodes(data=True):
        pseudo_graph.add_node(node, **attr)
    
    # Step 2: Add all original edges to the pseudo-graph
    for u, v, attr in G.edges(data=True):
        pseudo_graph.add_edge(u, v, **attr)

    # Step 3: Add edges from root nodes to all their descendants
    # Note: We don't create separate pseudo-root nodes, just add edges directly from roots
    logger.debug(f"Processing {len(root_nodes)} root nodes...")
    new_edges = []  # Track newly added edges for timestamp assignment
    for idx, root in enumerate(root_nodes):
        if idx % 400 == 0:
            logger.debug(f"  Processing root {idx+1}/{len(root_nodes)}: {root}")
        
        # Add edges from root to all descendants of the original root
        descendants = nx.descendants(G, root)
        for descendant in descendants:
            # Only add edge if it doesn't already exist
            if not pseudo_graph.has_edge(root, descendant):
                pseudo_graph.add_edge(root, descendant)
                new_edges.append((root, descendant))

    return pseudo_graph, new_edges


def add_timestamps_to_new_edges(graph, new_edges, original_G):
    """
    Add timestamps to newly added edges only, preserving timestamps of original edges.
    This is more efficient than regenerating timestamps for all edges.
    """
    if not new_edges:
        return graph
    
    # Get timestamp range from original graph
    timestamps = [edge[2]["time"] for edge in original_G.edges(data=True)]
    if not timestamps:
        return graph
    
    min_t, max_t = min(timestamps), max(timestamps)
    rand_t = np.random.randint(min_t, max_t, size=len(new_edges))
    
    # Only add timestamps to new edges (graph is still DiGraph at this point)
    for t, (src, dst) in zip(rand_t, new_edges):
        if graph.has_edge(src, dst):
            # Graph is DiGraph, so we can directly set the time attribute
            graph[src][dst]["time"] = t
    
    return graph


def main(graph: Union[nx.DiGraph, nx.MultiDiGraph], cfg) -> nx.MultiDiGraph:
    logger.debug(f"Starting RCAID pseudo graph transformation...")
    logger.debug(f"Original graph: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges")
    
    root_nodes = identify_root_nodes(graph)
    logger.debug(f"Identified {len(root_nodes)} root nodes")
    
    # Early filtering: check if any root has too many descendants
    use_pruning = cfg.preprocessing.transformation.rcaid_pseudo_graph.use_pruning
    if use_pruning:
        logger.debug("Pre-filtering roots with too many descendants...")
        total_nodes = graph.number_of_nodes()
        max_allowed = 1000
        filtered_roots = set()
        removed_roots = set()
        for root in root_nodes:
            num_descendants = len(list(nx.descendants(graph, root)))
            if num_descendants < max_allowed:
                filtered_roots.add(root)
            else:
                removed_roots.add(root)
        logger.debug(f"Filtered to {len(filtered_roots)} roots (removed {len(removed_roots)})")
        root_nodes = filtered_roots
    
    pseudo_graph, new_edges = create_pseudo_graph(graph, root_nodes)
    logger.debug(f"Pseudo graph created: {pseudo_graph.number_of_nodes()} nodes, {pseudo_graph.number_of_edges()} edges")
    logger.debug(f"Added {len(new_edges)} new edges from root nodes to descendants")
    
    # Only add timestamps to newly added edges, preserving original edge timestamps
    pseudo_graph = add_timestamps_to_new_edges(pseudo_graph, new_edges, graph)
    pseudo_graph = nx.MultiDiGraph(pseudo_graph)
    
    logger.debug(f"Final graph: {pseudo_graph.number_of_nodes()} nodes, {pseudo_graph.number_of_edges()} edges")

    return pseudo_graph
