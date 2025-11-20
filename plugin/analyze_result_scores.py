import json
import os
from collections import Counter, defaultdict
from typing import Dict, Tuple


def parse_result_file(path: str) -> Tuple[float, Counter]:
    print(f"Parsing file: {path}")
    with open(path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    # Extract scores (JSON block at the end)
    json_start = None
    for idx, line in enumerate(lines):
        if line == '{':
            json_start = idx
            break
    if json_start is None:
        print(f"lines: {lines[-5:]}")
        raise ValueError(f"Cannot find score JSON block in {path}")

    if lines[-1] == '}':
        json_block = "".join(lines[json_start:])
    else:
        json_block = "".join(lines[json_start:-1])
    print(f"json_block: {json_block}")
    scores = json.loads(json_block)
    average_score = sum(scores.values()) / len(scores)

    # Count event types
    event_counts: Counter = Counter()
    for line in lines:
        if "," not in line:
            continue
        parts = line.split(",")
        if len(parts) != 3:
            continue
        event_type = parts[1].strip()
        if event_type.startswith("EVENT_"):
            event_counts[event_type] += 1

    return average_score, event_counts


def analyze_directory(directory: str):
    per_file_results: Dict[str, Dict[str, float]] = {}
    weighted_totals: Dict[str, float] = defaultdict(float)
    weighted_counts: Dict[str, int] = defaultdict(int)
    all_events = set()

    for filename in os.listdir(directory):
        if not filename.endswith(".txt"):
            continue
        path = os.path.join(directory, filename)
        average_score, event_counts = parse_result_file(path)

        per_file_results[filename] = {
            "average_score": average_score,
            "event_counts": dict(event_counts),
        }

        for event, count in event_counts.items():
            weighted_totals[event] += average_score * count
            weighted_counts[event] += count
            all_events.add(event)

    weighted_average_scores = {
        event: weighted_totals[event] / weighted_counts[event]
        for event in weighted_totals
        if weighted_counts[event] > 0
    }

    return per_file_results, weighted_average_scores, sorted(all_events)


if __name__ == "__main__":
    target_dir = "./darpa-english-score-prefix-results/theia/"
    per_file, weighted_avg, all_events = analyze_directory(target_dir)

    print("Per-file results:")
    for filename, info in per_file.items():
        print(f"\n{filename}")
        print(f"  average_score: {info['average_score']:.4f}")
        print("  event_counts:")
        for event, count in sorted(info["event_counts"].items()):
            print(f"    {event}: {count}")

    print("\nWeighted average scores per event type:")
    for event, avg in sorted(weighted_avg.items()):
        print(f"  {event}: {avg:.4f}")

    print("\nAll event types encountered:")
    for event in all_events:
        print(f"  {event}")

