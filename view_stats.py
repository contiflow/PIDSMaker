#!/usr/bin/env python3
"""
Script to view stats.pth files from PIDSMaker evaluation.

These files contain aggregated metrics like:
- adp_score
- discrim_score_att_*
- discrimination
- recall_if_all_attacks_detected
- tps_*
- discrim_tp_att_*
etc.

Usage:
    python view_stats.py <path_to_stats.pth>
    
Example:
    python view_stats.py artifacts/detection/evaluation/.../CADETS_E3/precision_recall_dir/stats_model_epoch_11.pth
"""

import sys
import torch
import json

def view_stats(filepath):
    """Load and display stats from stats.pth file."""
    try:
        # Load the stats file
        print(f"Loading {filepath}...")
        stats = torch.load(filepath, map_location='cpu')
        
        print("\n" + "="*80)
        print("STATS.PTH FILE INFORMATION")
        print("="*80)
        
        # Basic info
        print(f"\nType: {type(stats)}")
        print(f"Number of metrics: {len(stats)}")
        
        if not stats:
            print("File is empty!")
            return
        
        # Group metrics by category
        categories = {
            "Basic Metrics": [],
            "Attack Detection": [],
            "Discrimination Scores": [],
            "True Positives": [],
            "Discrimination TPs": [],
            "Other": []
        }
        
        for key, value in stats.items():
            if any(x in key for x in ['precision', 'recall', 'f1', 'accuracy', 'auc']):
                categories["Basic Metrics"].append((key, value))
            elif 'attack' in key.lower() or 'adp' in key.lower():
                categories["Attack Detection"].append((key, value))
            elif 'discrim_score' in key or 'discrimination' in key:
                categories["Discrimination Scores"].append((key, value))
            elif key.startswith('tps_'):
                categories["True Positives"].append((key, value))
            elif 'discrim_tp' in key:
                categories["Discrimination TPs"].append((key, value))
            else:
                categories["Other"].append((key, value))
        
        # Print by category
        for category, items in categories.items():
            if items:
                print(f"\n" + "-"*80)
                print(f"{category.upper()}")
                print("-"*80)
                for key, value in sorted(items):
                    # Format value nicely
                    if isinstance(value, float):
                        print(f"  {key}: {value:.6f}")
                    elif isinstance(value, (list, tuple)) and len(str(value)) > 100:
                        print(f"  {key}: {type(value).__name__} with {len(value)} items")
                        if len(value) <= 10:
                            print(f"    {value}")
                    else:
                        print(f"  {key}: {value}")
        
        # Save to JSON for easy viewing
        json_file = filepath.replace('.pth', '.json')
        # Convert to JSON-serializable format
        json_stats = {}
        for k, v in stats.items():
            if isinstance(v, (int, float, str, bool, type(None))):
                json_stats[k] = v
            elif isinstance(v, (list, tuple)):
                json_stats[k] = [str(item) if not isinstance(item, (int, float, str, bool)) else item for item in v]
            else:
                json_stats[k] = str(v)
        
        with open(json_file, 'w') as f:
            json.dump(json_stats, f, indent=2, ensure_ascii=False)
        print(f"\n" + "="*80)
        print(f"Stats also saved to: {json_file}")
        
    except Exception as e:
        print(f"Error loading file: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    
    filepath = sys.argv[1]
    view_stats(filepath)

