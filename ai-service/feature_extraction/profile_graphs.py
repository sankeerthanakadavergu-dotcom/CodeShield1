import gzip
import json
from pathlib import Path

GRAPH_DIR = Path(r"E:\CodeShield_Data\devign_ast")

FILES = [
    "train_ast_graphs.jsonl.gz",
    "valid_ast_graphs.jsonl.gz",
    "test_ast_graphs.jsonl.gz"
]

for filename in FILES:
    path = GRAPH_DIR / filename

    print(f"\nProcessing: {filename}")

    count = 0
    large_graphs = []

    with gzip.open(path, "rt", encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            graph = record["graph"]
            nodes = graph["node_count"]

            count += 1

            if nodes > 5000:
                large_graphs.append({
                    "sample_id": record["sample_id"],
                    "nodes": nodes
                })

    print("Total graphs:", count)
    print("Graphs above 5000 nodes:", len(large_graphs))
    print("Largest graphs:")

    for graph in sorted(
        large_graphs,
        key=lambda x: x["nodes"],
        reverse=True
    )[:10]:
        print(graph)