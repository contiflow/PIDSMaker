#!/usr/bin/env python3
"""
Read edges (src_uuid, dst_uuid) from CSV file and add/delete them to/from the event_table in the database

Usage:
    python add-edges-database.py <csv_file> [OPTIONS]

Options:
    --database, -d DATABASE      Database name (default: postgres)
    --host, -H HOST              Database host (default: auto-detect)
    --port, -p PORT              Database port (default: 5432)
    --user, -u USER              Database username (default: postgres)
    --password, -P PASSWORD      Database password (default: postgres)
    --delete, --remove           Delete edges instead of adding them (default: False)
    --operation, -o OPERATION    Operation type (default: get the most common from existing data)
                                 When deleting, only delete edges matching this operation (if specified)
    --timestamp, -t TIMESTAMP   Timestamp in nanoseconds (default: use average timestamp from existing data)
                                 When deleting, only delete edges matching this timestamp (if specified)
    --match-operation            When deleting, only delete edges matching the specified operation
    --match-timestamp            When deleting, only delete edges matching the specified timestamp
    --dry-run                    Preview deletion without actually deleting (only for delete mode)
    --force                      Skip confirmation prompts when deleting
    --degree-threshold, --thres THRESHOLD
                                 Maximum degree threshold for pruning (edges connected to nodes 
                                 with degree > threshold will be skipped, default: no pruning)

Examples:
    # Basic usage - add edges
    python add-edges-database.py edges.csv

    # Preview deletion without actually deleting (RECOMMENDED first step)
    python add-edges-database.py edges.csv --delete --dry-run

    # Delete edges (matches by src_node and dst_node only - WARNING: may delete multiple records)
    python add-edges-database.py edges.csv --delete

    # Delete edges matching specific operation (safer - more specific matching)
    python add-edges-database.py edges.csv --delete --operation EVENT_WRITE --match-operation

    # Delete edges matching specific operation and timestamp (most specific)
    python add-edges-database.py edges.csv --delete --operation EVENT_WRITE --timestamp 1234567890 --match-operation --match-timestamp

    # Delete without confirmation prompt
    python add-edges-database.py edges.csv --delete --force

    # With custom database connection
    python add-edges-database.py edges.csv --host postgres --database mydb --user myuser

    # With degree pruning (skip edges connected to nodes with degree > 1000)
    python add-edges-database.py edges.csv --degree-threshold 1000

CSV file format:
    src_uuid,dst_uuid
    uuid1,uuid2
    uuid3,uuid4
    ...
"""

import csv
import sys
import uuid
import argparse
import psycopg2
from psycopg2 import extras as ex
from collections import defaultdict


def get_uuid_to_node_info(cur):
    """
    Get UUID to (index_id, hash_id) mapping from all node tables
    
    Returns:
        dict: {uuid: (index_id, hash_id)}
    """
    uuid_to_info = {}
    
    # Query all node tables
    queries = {
        "file": "SELECT node_uuid, index_id, hash_id FROM file_node_table;",
        "netflow": "SELECT node_uuid, index_id, hash_id FROM netflow_node_table;",
        "subject": "SELECT node_uuid, index_id, hash_id FROM subject_node_table;",
    }
    
    for _, query in queries.items():
        cur.execute(query)
        rows = cur.fetchall()
        for row in rows:
            node_uuid, index_id, hash_id = row
            uuid_to_info[str(node_uuid)] = (int(index_id), str(hash_id))
    
    return uuid_to_info


def get_reference_values(cur):
    """
    Get reference values from existing edges (most common operation and timestamp range)
    
    Returns:
        tuple: (most_common_operation, avg_timestamp, min_timestamp, max_timestamp)
    """
    # Get the most common operation
    cur.execute("SELECT operation, COUNT(*) as cnt FROM event_table GROUP BY operation ORDER BY cnt DESC LIMIT 1;")
    result = cur.fetchone()
    most_common_operation = result[0] if result else "EVENT_WRITE"  # Default value
    
    # Get timestamp statistics
    cur.execute("SELECT AVG(timestamp_rec), MIN(timestamp_rec), MAX(timestamp_rec) FROM event_table;")
    result = cur.fetchone()
    if result and result[0]:
        avg_timestamp = int(result[0])
        min_timestamp = int(result[1])
        max_timestamp = int(result[2])
    else:
        # If no existing data, use current time (nanoseconds)
        import time
        avg_timestamp = int(time.time() * 1_000_000_000)
        min_timestamp = avg_timestamp - 86400_000_000_000  # 1 day ago
        max_timestamp = avg_timestamp + 86400_000_000_000   # 1 day later
    
    return most_common_operation, avg_timestamp, min_timestamp, max_timestamp


def generate_event_uuid():
    """Generate a new event UUID"""
    return str(uuid.uuid4())


def get_node_degrees(cur):
    """
    Get node degrees from event_table (count edges where node appears as src or dst)
    
    Returns:
        dict: {hash_id: degree} - degree is the total number of edges connected to this node
    """
    degrees = defaultdict(int)
    
    # Count edges where node is source
    cur.execute("SELECT src_node, COUNT(*) FROM event_table GROUP BY src_node;")
    for row in cur.fetchall():
        hash_id, count = row
        degrees[str(hash_id)] += int(count)
    
    # Count edges where node is destination
    cur.execute("SELECT dst_node, COUNT(*) FROM event_table GROUP BY dst_node;")
    for row in cur.fetchall():
        hash_id, count = row
        degrees[str(hash_id)] += int(count)
    
    return degrees


def read_csv_edges(csv_file):
    """
    Read edges from CSV file
    
    Parameters:
        csv_file: Path to CSV file
        
    Returns:
        list: [(src_uuid, dst_uuid), ...]
    """
    edges = []
    try:
        with open(csv_file, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            # Skip header row (if present)
            first_row = next(reader, None)
            if first_row is not None:
                if len(first_row) >= 2 and (first_row[0].lower() in ['src_uuid', 'src', 'source'] or 
                             first_row[1].lower() in ['dst_uuid', 'dst', 'destination']):
                    pass  # Skip header row
                else:
                    # First row is data, need to process
                    if len(first_row) >= 2:
                        edges.append((first_row[0].strip(), first_row[1].strip()))
            
            # Read remaining rows
            for row in reader:
                if len(row) >= 2:
                    src_uuid = row[0].strip()
                    dst_uuid = row[1].strip()
                    if src_uuid and dst_uuid:
                        edges.append((src_uuid, dst_uuid))

    except FileNotFoundError:
        print(f"Error: File '{csv_file}' does not exist")
        sys.exit(1)
    except Exception as e:
        print(f"Error: Failed to read CSV file: {e}")
        sys.exit(1)
    
    return edges


def add_edges_to_database(
    csv_file,
    database,
    host=None,
    port=5432,
    user="postgres",
    password="postgres",
    operation=None,
    timestamp=None,
    degree_threshold=None,
):
    """
    Read edges from CSV file and add them to the database
    
    Parameters:
        csv_file: Path to CSV file
        database: Database name
        host: Database host (None means use default)
        port: Database port
        user: Database username
        password: Database password
        operation: Operation type (if None, get the most common from existing data)
        timestamp: Timestamp (if None, use average timestamp from existing data)
        degree_threshold: Maximum degree threshold for pruning (if None, no pruning)
    """
    # Read CSV file
    print(f"Reading CSV file: {csv_file}")
    edges = read_csv_edges(csv_file)
    print(f"Found {len(edges)} edges")
    
    if len(edges) == 0:
        print("Warning: No valid edge data in CSV file")
        return
    
    # Connect to database
    # Auto-detect Docker container environment
    import os
    if host is None:
        # Check environment variable DB_HOST (set by Docker Compose)
        host = os.environ.get('DB_HOST')
        if host:
            print(f"Detected environment variable DB_HOST={host}")
    
    # If still no host, try using 'postgres' (Docker container name)
    if host is None:
        # Check if in container environment (by checking /home/pids path or other container features)
        if os.path.exists('/home/pids') or os.environ.get('COMPOSE_PROJECT_NAME'):
            host = 'postgres'
            print(f"Detected container environment, using default host: {host}")
    
    print(f"Connecting to database: {database}" + (f" (host: {host})" if host else " (local socket)"))
    try:
        if host:
            connect = psycopg2.connect(
                database=database,
                host=host,
                user=user,
                password=password,
                port=port,
            )
        else:
            connect = psycopg2.connect(
                database=database,
                user=user,
                password=password,
                port=port,
            )
        cur = connect.cursor()
    except Exception as e:
        print(f"Error: Failed to connect to database: {e}")
        if host is None:
            print("\nHint: If running in Docker container, use --host postgres parameter")
            print("   Example: python add_edges_from_csv.py file.csv --host postgres")
        sys.exit(1)
    
    # Get UUID to node info mapping
    print("Querying node information...")
    uuid_to_info = get_uuid_to_node_info(cur)
    print(f"Found {len(uuid_to_info)} nodes")
    
    # Get node degrees if pruning is enabled
    node_degrees = {}
    if degree_threshold is not None:
        print("Querying node degrees...")
        node_degrees = get_node_degrees(cur)
        print(f"Found degrees for {len(node_degrees)} nodes")
        if len(node_degrees) > 0:
            all_degrees = sorted(node_degrees.values(), reverse=True)
            print(f"Degree statistics: min={min(all_degrees)}, max={max(all_degrees)}, "
                  f"median={all_degrees[len(all_degrees)//2] if all_degrees else 0}")
            print(f"Top 10 degrees: {all_degrees[:10]}")
            print(f"Using degree threshold: {degree_threshold}")
    
    # Get reference values
    print("Getting reference values...")
    ref_operation, ref_avg_timestamp, ref_min_timestamp, ref_max_timestamp = get_reference_values(cur)
    print(f"Most common operation type: {ref_operation}")
    print(f"Timestamp range: {ref_min_timestamp} - {ref_max_timestamp}")
    
    # Use provided values or reference values
    if operation is None:
        operation = ref_operation
    if timestamp is None:
        timestamp = ref_avg_timestamp
    
    # Prepare data for insertion
    print("Preparing data for insertion...")
    datalist = []
    missing_nodes = set()
    pruned_edges = 0
    added_edges = 0
    failed_edges = 0
    
    for src_uuid, dst_uuid in edges:
        # Check if nodes exist
        if src_uuid not in uuid_to_info:
            missing_nodes.add(src_uuid)
            failed_edges += 1
            continue
        if dst_uuid not in uuid_to_info:
            missing_nodes.add(dst_uuid)
            failed_edges += 1
            continue
        
        # Get node information
        src_index_id, src_hash_id = uuid_to_info[src_uuid]
        dst_index_id, dst_hash_id = uuid_to_info[dst_uuid]
        
        # Check degree threshold if pruning is enabled
        if degree_threshold is not None:
            src_degree = node_degrees.get(src_hash_id, 0)
            dst_degree = node_degrees.get(dst_hash_id, 0)
            
            if src_degree > degree_threshold or dst_degree > degree_threshold:
                pruned_edges += 1
                continue
        
        # Generate new event UUID
        event_uuid = generate_event_uuid()
        
        # Prepare data for insertion
        # Format: [src_node, src_index_id, operation, dst_node, dst_index_id, event_uuid, timestamp_rec]
        # Note: src_node and dst_node use hash_id
        datalist.append([
            src_hash_id,      # src_node (hash_id)
            str(src_index_id),  # src_index_id
            operation,        # operation
            dst_hash_id,      # dst_node (hash_id)
            str(dst_index_id),  # dst_index_id
            event_uuid,       # event_uuid
            timestamp,        # timestamp_rec
        ])
        added_edges += 1
    
    # Report statistics
    print(f"\nEdge processing statistics:")
    print(f"  Successfully added edges: {added_edges}")
    if degree_threshold is not None:
        print(f"  Pruned edges (degree > {degree_threshold}): {pruned_edges}")
    print(f"  Failed to add edges (missing nodes): {failed_edges}")
    
    # Report missing nodes
    if missing_nodes:
        print(f"\nWarning: The following {len(missing_nodes)} nodes do not exist in the database and will be skipped:")
        for node in list(missing_nodes)[:10]:  # Only show first 10
            print(f"  - {node}")
        if len(missing_nodes) > 10:
            print(f"  ... and {len(missing_nodes) - 10} more nodes")
    
    if len(datalist) == 0:
        print("Error: No valid data to insert")
        connect.close()
        return
    
    # Batch insert data
    print(f"\nInserting {len(datalist)} edges into database...")
    try:
        sql = """INSERT INTO event_table 
                 (src_node, src_index_id, operation, dst_node, dst_index_id, event_uuid, timestamp_rec)
                 VALUES %s"""
        ex.execute_values(cur, sql, datalist, page_size=50000)
        connect.commit()
        print(f"Successfully inserted {len(datalist)} edges")
    except Exception as e:
        connect.rollback()
        print(f"Error: Failed to insert data: {e}")
        sys.exit(1)
    finally:
        cur.close()
        connect.close()


def count_edges_to_delete(cur, edges_to_delete, match_operation, match_timestamp, operation, timestamp):
    """
    Count how many records will be deleted for each edge
    
    Returns:
        dict: {(src_hash_id, dst_hash_id): count}
    """
    counts = {}
    
    where_conditions = ["src_node = %s", "dst_node = %s"]
    if match_operation and operation:
        where_conditions.append("operation = %s")
    if match_timestamp and timestamp is not None:
        where_conditions.append("timestamp_rec = %s")
    
    where_clause = " AND ".join(where_conditions)
    
    for src_hash_id, dst_hash_id in edges_to_delete:
        params = [src_hash_id, dst_hash_id]
        if match_operation and operation:
            params.append(operation)
        if match_timestamp and timestamp is not None:
            params.append(timestamp)
        
        sql = f"SELECT COUNT(*) FROM event_table WHERE {where_clause}"
        cur.execute(sql, params)
        count = cur.fetchone()[0]
        counts[(src_hash_id, dst_hash_id)] = count
    
    return counts


def delete_edges_from_database(
    csv_file,
    database,
    host=None,
    port=5432,
    user="postgres",
    password="postgres",
    operation=None,
    timestamp=None,
    match_operation=False,
    match_timestamp=False,
    degree_threshold=None,
    dry_run=False,
    force=False,
):
    """
    Read edges from CSV file and delete them from the database
    
    Parameters:
        csv_file: Path to CSV file
        database: Database name
        host: Database host (None means use default)
        port: Database port
        user: Database username
        password: Database password
        operation: Operation type to match (only used if match_operation is True)
        timestamp: Timestamp to match (only used if match_timestamp is True)
        match_operation: If True, only delete edges matching the specified operation
        match_timestamp: If True, only delete edges matching the specified timestamp
        degree_threshold: Maximum degree threshold for pruning (if None, no pruning)
    """
    # Read CSV file
    print(f"Reading CSV file: {csv_file}")
    edges = read_csv_edges(csv_file)
    print(f"Found {len(edges)} edges")
    
    if len(edges) == 0:
        print("Warning: No valid edge data in CSV file")
        return
    
    # Connect to database
    # Auto-detect Docker container environment
    import os
    if host is None:
        # Check environment variable DB_HOST (set by Docker Compose)
        host = os.environ.get('DB_HOST')
        if host:
            print(f"Detected environment variable DB_HOST={host}")
    
    # If still no host, try using 'postgres' (Docker container name)
    if host is None:
        # Check if in container environment (by checking /home/pids path or other container features)
        if os.path.exists('/home/pids') or os.environ.get('COMPOSE_PROJECT_NAME'):
            host = 'postgres'
            print(f"Detected container environment, using default host: {host}")
    
    print(f"Connecting to database: {database}" + (f" (host: {host})" if host else " (local socket)"))
    try:
        if host:
            connect = psycopg2.connect(
                database=database,
                host=host,
                user=user,
                password=password,
                port=port,
            )
        else:
            connect = psycopg2.connect(
                database=database,
                user=user,
                password=password,
                port=port,
            )
        cur = connect.cursor()
    except Exception as e:
        print(f"Error: Failed to connect to database: {e}")
        if host is None:
            print("\nHint: If running in Docker container, use --host postgres parameter")
            print("   Example: python add_edges_from_csv.py file.csv --host postgres")
        sys.exit(1)
    
    # Get UUID to node info mapping
    print("Querying node information...")
    uuid_to_info = get_uuid_to_node_info(cur)
    print(f"Found {len(uuid_to_info)} nodes")
    
    # Get node degrees if pruning is enabled
    node_degrees = {}
    if degree_threshold is not None:
        print("Querying node degrees...")
        node_degrees = get_node_degrees(cur)
        print(f"Found degrees for {len(node_degrees)} nodes")
        if len(node_degrees) > 0:
            all_degrees = sorted(node_degrees.values(), reverse=True)
            print(f"Degree statistics: min={min(all_degrees)}, max={max(all_degrees)}, "
                  f"median={all_degrees[len(all_degrees)//2] if all_degrees else 0}")
            print(f"Top 10 degrees: {all_degrees[:10]}")
            print(f"Using degree threshold: {degree_threshold}")
    
    # Prepare data for deletion
    print("Preparing data for deletion...")
    edges_to_delete = []
    missing_nodes = set()
    pruned_edges = 0
    processed_edges = 0
    failed_edges = 0
    
    for src_uuid, dst_uuid in edges:
        # Check if nodes exist
        if src_uuid not in uuid_to_info:
            missing_nodes.add(src_uuid)
            failed_edges += 1
            continue
        if dst_uuid not in uuid_to_info:
            missing_nodes.add(dst_uuid)
            failed_edges += 1
            continue
        
        # Get node information
        src_index_id, src_hash_id = uuid_to_info[src_uuid]
        dst_index_id, dst_hash_id = uuid_to_info[dst_uuid]
        
        # Check degree threshold if pruning is enabled
        if degree_threshold is not None:
            src_degree = node_degrees.get(src_hash_id, 0)
            dst_degree = node_degrees.get(dst_hash_id, 0)
            
            if src_degree > degree_threshold or dst_degree > degree_threshold:
                pruned_edges += 1
                continue
        
        # Store edge information for deletion
        edges_to_delete.append((src_hash_id, dst_hash_id))
        processed_edges += 1
    
    # Report statistics
    print(f"\nEdge processing statistics:")
    print(f"  Edges to delete: {processed_edges}")
    if degree_threshold is not None:
        print(f"  Pruned edges (degree > {degree_threshold}): {pruned_edges}")
    print(f"  Failed to process edges (missing nodes): {failed_edges}")
    
    # Report missing nodes
    if missing_nodes:
        print(f"\nWarning: The following {len(missing_nodes)} nodes do not exist in the database and will be skipped:")
        for node in list(missing_nodes)[:10]:  # Only show first 10
            print(f"  - {node}")
        if len(missing_nodes) > 10:
            print(f"  ... and {len(missing_nodes) - 10} more nodes")
    
    if len(edges_to_delete) == 0:
        print("Error: No valid edges to delete")
        connect.close()
        return
    
    # Build DELETE query
    print(f"\n{'[DRY RUN] ' if dry_run else ''}Deleting edges from database...")
    print(f"  Match criteria:")
    print(f"    - src_node and dst_node: always matched")
    if match_operation:
        print(f"    - operation: {operation}")
    else:
        print(f"    - operation: not matched (all operations)")
        if not dry_run:
            print(f"      ⚠️  WARNING: This will delete ALL records matching src_node and dst_node, regardless of operation!")
    if match_timestamp:
        print(f"    - timestamp: {timestamp}")
    else:
        print(f"    - timestamp: not matched (all timestamps)")
        if not dry_run:
            print(f"      ⚠️  WARNING: This will delete ALL records matching src_node and dst_node, regardless of timestamp!")
    
    # Preview deletion: count how many records will be deleted
    print(f"\nCounting records that will be deleted...")
    edge_counts = count_edges_to_delete(cur, edges_to_delete, match_operation, match_timestamp, operation, timestamp)
    
    total_records = sum(edge_counts.values())
    edges_with_multiple = [(edge, count) for edge, count in edge_counts.items() if count > 1]
    edges_with_zero = [(edge, count) for edge, count in edge_counts.items() if count == 0]
    
    print(f"\nDeletion preview:")
    print(f"  Total edge pairs to process: {len(edges_to_delete)}")
    print(f"  Total records that will be deleted: {total_records}")
    print(f"  Edge pairs with multiple records: {len(edges_with_multiple)}")
    print(f"  Edge pairs with no matching records: {len(edges_with_zero)}")
    
    if edges_with_multiple:
        print(f"\n  ⚠️  Warning: The following edge pairs have multiple records (will delete all):")
        for edge, count in sorted(edges_with_multiple, key=lambda x: x[1], reverse=True)[:10]:
            src_hash, dst_hash = edge
            print(f"    - (src: {src_hash[:16]}..., dst: {dst_hash[:16]}...): {count} records")
        if len(edges_with_multiple) > 10:
            print(f"    ... and {len(edges_with_multiple) - 10} more edge pairs with multiple records")
    
    if not match_operation and not match_timestamp and total_records > len(edges_to_delete):
        print(f"\n  ⚠️  CRITICAL WARNING: Only matching src_node and dst_node!")
        print(f"      You are about to delete {total_records} records for {len(edges_to_delete)} edge pairs.")
        print(f"      Average {total_records / len(edges_to_delete):.1f} records per edge pair.")
        print(f"      Consider using --match-operation and/or --match-timestamp to be more specific.")
    
    if dry_run:
        print(f"\n[DRY RUN] No records were actually deleted.")
        cur.close()
        connect.close()
        return
    
    # Ask for confirmation if not forced and deletion is significant
    if not force and total_records > 0:
        if not match_operation and not match_timestamp:
            print(f"\n⚠️  You are about to delete {total_records} records without matching operation/timestamp.")
            print(f"   This may delete more records than intended!")
            response = input("   Continue? (yes/no): ").strip().lower()
            if response not in ['yes', 'y']:
                print("Deletion cancelled.")
                cur.close()
                connect.close()
                return
        elif total_records > len(edges_to_delete) * 2:
            print(f"\n⚠️  You are about to delete {total_records} records.")
            response = input("   Continue? (yes/no): ").strip().lower()
            if response not in ['yes', 'y']:
                print("Deletion cancelled.")
                cur.close()
                connect.close()
                return
    
    try:
        deleted_count = 0
        
        # Build WHERE clause
        where_conditions = ["src_node = %s", "dst_node = %s"]
        
        if match_operation and operation:
            where_conditions.append("operation = %s")
        
        if match_timestamp and timestamp is not None:
            where_conditions.append("timestamp_rec = %s")
        
        where_clause = " AND ".join(where_conditions)
        
        # Optimize deletion based on matching criteria
        if not match_operation and not match_timestamp:
            # Can use batch deletion with IN clause for better performance
            # Group edges by (src, dst) pairs and delete in batches
            batch_size = 1000
            for i in range(0, len(edges_to_delete), batch_size):
                batch = edges_to_delete[i:i + batch_size]
                
                # Build IN clause for batch deletion
                src_nodes = [edge[0] for edge in batch]
                dst_nodes = [edge[1] for edge in batch]
                
                # Use tuple matching for better performance
                sql = """DELETE FROM event_table 
                         WHERE (src_node, dst_node) IN %s"""
                cur.execute(sql, (tuple(zip(src_nodes, dst_nodes)),))
                deleted_count += cur.rowcount
        else:
            # Need to match operation/timestamp, delete one by one or in smaller batches
            batch_size = 100
            for i in range(0, len(edges_to_delete), batch_size):
                batch = edges_to_delete[i:i + batch_size]
                
                for src_hash_id, dst_hash_id in batch:
                    params = [src_hash_id, dst_hash_id]
                    if match_operation and operation:
                        params.append(operation)
                    if match_timestamp and timestamp is not None:
                        params.append(timestamp)
                    
                    sql = f"DELETE FROM event_table WHERE {where_clause}"
                    cur.execute(sql, params)
                    deleted_count += cur.rowcount
        
        connect.commit()
        print(f"Successfully deleted {deleted_count} edge records")
        
        if deleted_count == 0:
            print("Warning: No edges were deleted. Check if the edges exist in the database and match the criteria.")
        
    except Exception as e:
        connect.rollback()
        print(f"Error: Failed to delete data: {e}")
        sys.exit(1)
    finally:
        cur.close()
        connect.close()


def main():
    parser = argparse.ArgumentParser(
        description="Read edges from CSV file and add/delete them to/from the event_table in the database. "
                    "Supports degree-based pruning to skip edges connected to high-degree nodes.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage - add edges
  python add-edges-database.py edges.csv

  # Preview deletion without actually deleting (recommended first step)
  python add-edges-database.py edges.csv --delete --dry-run

  # Delete edges (matches by src_node and dst_node only - WARNING: may delete multiple records per edge)
  python add-edges-database.py edges.csv --delete

  # Delete edges matching specific operation (safer - more specific matching)
  python add-edges-database.py edges.csv --delete --operation EVENT_WRITE --match-operation

  # Delete edges matching specific operation and timestamp (most specific)
  python add-edges-database.py edges.csv --delete --operation EVENT_WRITE --timestamp 1234567890 --match-operation --match-timestamp

  # Delete without confirmation prompt
  python add-edges-database.py edges.csv --delete --force

  # With custom database connection
  python add-edges-database.py edges.csv --host postgres --database mydb

  # With degree pruning (skip edges connected to nodes with degree > 1000)
  python add-edges-database.py edges.csv --degree-threshold 1000
        """
    )
    parser.add_argument("csv_file", help="Path to CSV file (format: src_uuid,dst_uuid)")
    parser.add_argument("--database", "-d", default="postgres", help="Database name (default: postgres)")
    parser.add_argument("--host", "-H", default=None, help="Database host (default: auto-detect, will use 'postgres' or DB_HOST env var in container)")
    parser.add_argument("--port", "-p", type=int, default=5432, help="Database port (default: 5432)")
    parser.add_argument("--user", "-u", default="postgres", help="Database username (default: postgres)")
    parser.add_argument("--password", "-P", default="postgres", help="Database password (default: postgres)")
    parser.add_argument("--delete", "--remove", action="store_true", help="Delete edges instead of adding them")
    parser.add_argument("--operation", "-o", default=None, help="Operation type (default: get the most common from existing data). When deleting, only used if --match-operation is specified")
    parser.add_argument("--timestamp", "-t", type=int, default=None, help="Timestamp (nanoseconds) (default: use average timestamp from existing data). When deleting, only used if --match-timestamp is specified")
    parser.add_argument("--match-operation", action="store_true", help="When deleting, only delete edges matching the specified operation")
    parser.add_argument("--match-timestamp", action="store_true", help="When deleting, only delete edges matching the specified timestamp")
    parser.add_argument("--dry-run", action="store_true", help="Preview deletion without actually deleting (only for delete mode)")
    parser.add_argument("--force", action="store_true", help="Skip confirmation prompts when deleting")
    parser.add_argument("--degree-threshold", "--thres", type=int, default=None, help="Maximum degree threshold for pruning (edges connected to nodes with degree > threshold will be skipped)")
    
    args = parser.parse_args()
    
    if args.delete:
        delete_edges_from_database(
            csv_file=args.csv_file,
            database=args.database,
            host=args.host,
            port=args.port,
            user=args.user,
            password=args.password,
            operation=args.operation,
            timestamp=args.timestamp,
            match_operation=args.match_operation,
            match_timestamp=args.match_timestamp,
            degree_threshold=args.degree_threshold,
            dry_run=args.dry_run,
            force=args.force,
        )
    else:
        add_edges_to_database(
            csv_file=args.csv_file,
            database=args.database,
            host=args.host,
            port=args.port,
            user=args.user,
            password=args.password,
            operation=args.operation,
            timestamp=args.timestamp,
            degree_threshold=args.degree_threshold,
        )


if __name__ == "__main__":
    main()

