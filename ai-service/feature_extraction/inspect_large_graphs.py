import gzip
import json
from pathlib import Path
from collections import Counter

GRAPH_DIR = Path(r"E:\CodeShield_Data\devign_ast")

files = [
    "train_ast_graphs.jsonl.gz",
    "valid_ast_graphs.jsonl.gz",
    "test_ast_graphs.jsonl.gz"
]

for filename in files:
    print(f"\n{'=' * 55}")
    print(filename)
    print('=' * 55)

    type_counts = Counter()
    total_large = 0

    with gzip.open(GRAPH_DIR / filename, "rt", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            graph = record["graph"]

            if graph["node_count"] > 5000:
                total_large += 1

                for node in graph["nodes"]:
                    type_counts[node["type"]] += 1

    print("Large graphs:", total_large)
    print("Most common node types:")

    for node_type, count in type_counts.most_common(15):
        print(f"{node_type}: {count}")