#!/usr/bin/env python3
"""
Script to view and analyze results.pth files from PIDSMaker evaluation.

Usage:
    python view_results.py <path_to_results.pth>
    
Example:
    python view_results.py artifacts/detection/evaluation/.../CADETS_E3/results/results.pth
"""

import sys
import torch
from collections import defaultdict

def view_results(filepath):
    """Load and display information about results.pth file."""
    try:
        # Load the results file
        print(f"Loading {filepath}...")
        results = torch.load(filepath, map_location='cpu')
        
        print("\n" + "="*80)
        print("RESULTS.PTH FILE INFORMATION")
        print("="*80)
        
        # Basic info
        print(f"\nType: {type(results)}")
        print(f"Number of nodes: {len(results)}")
        
        if not results:
            print("File is empty!")
            return
        
        # Get a sample entry to understand structure
        sample_node_id = list(results.keys())[0]
        sample_result = results[sample_node_id]
        
        print(f"\nSample node ID: {sample_node_id}")
        print(f"Sample result structure:")
        for key, value in sample_result.items():
            value_type = type(value).__name__
            if hasattr(value, 'shape'):
                print(f"  {key}: {value_type}, shape={value.shape}")
            elif hasattr(value, '__len__') and not isinstance(value, str):
                print(f"  {key}: {value_type}, length={len(value)}")
            else:
                print(f"  {key}: {value_type}, value={value}")
        
        # Statistics
        print(f"\n" + "-"*80)
        print("STATISTICS")
        print("-"*80)
        
        # Count true positives, false positives, etc.
        stats = {
            'total_nodes': len(results),
            'malicious_nodes': 0,
            'predicted_malicious': 0,
            'true_positives': 0,
            'false_positives': 0,
            'true_negatives': 0,
            'false_negatives': 0,
            'seen_in_training': 0,
        }
        
        scores = []
        for node_id, result in results.items():
            y_true = result.get('y_true', 0)
            y_hat = result.get('y_hat', 0)
            score = result.get('score', 0.0)
            is_seen = result.get('is_seen', 0)
            
            if y_true == 1:
                stats['malicious_nodes'] += 1
            if y_hat == 1:
                stats['predicted_malicious'] += 1
            if y_true == 1 and y_hat == 1:
                stats['true_positives'] += 1
            elif y_true == 0 and y_hat == 1:
                stats['false_positives'] += 1
            elif y_true == 0 and y_hat == 0:
                stats['true_negatives'] += 1
            elif y_true == 1 and y_hat == 0:
                stats['false_negatives'] += 1
            
            if is_seen == 1:
                stats['seen_in_training'] += 1
            
            scores.append(score)
        
        # Print statistics
        for key, value in stats.items():
            print(f"{key}: {value}")
        
        if scores:
            import numpy as np
            scores_array = np.array(scores)
            print(f"\nScore statistics:")
            print(f"  Min: {scores_array.min():.6f}")
            print(f"  Max: {scores_array.max():.6f}")
            print(f"  Mean: {scores_array.mean():.6f}")
            print(f"  Median: {np.median(scores_array):.6f}")
            print(f"  Std: {scores_array.std():.6f}")
        
        # Calculate precision, recall, F1
        tp = stats['true_positives']
        fp = stats['false_positives']
        fn = stats['false_negatives']
        tn = stats['true_negatives']
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0.0
        
        print(f"\n" + "-"*80)
        print("PERFORMANCE METRICS")
        print("-"*80)
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1 Score: {f1:.4f}")
        print(f"Accuracy: {accuracy:.4f}")
        
        # Show some examples
        print(f"\n" + "-"*80)
        print("SAMPLE ENTRIES (first 5 malicious nodes)")
        print("-"*80)
        count = 0
        for node_id, result in results.items():
            if result.get('y_true', 0) == 1 and count < 5:
                print(f"\nNode ID: {node_id}")
                for key, value in result.items():
                    print(f"  {key}: {value}")
                count += 1
        
    except Exception as e:
        print(f"Error loading file: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    
    filepath = sys.argv[1]
    view_results(filepath)

