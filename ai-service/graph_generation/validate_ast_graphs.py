import gzip
import json
from pathlib import Path
from collections import Counter

DATA_DIR = Path(r"E:\CodeShield_Data\devign_ast")

FILES = {
    "TRAIN": (DATA_DIR / "train_ast_graphs.jsonl.gz", 21854),
    "VALID": (DATA_DIR / "valid_ast_graphs.jsonl.gz", 2732),
    "TEST":  (DATA_DIR / "test_ast_graphs.jsonl.gz", 2732),
}

def validate_file(name, path, expected):
    print(f"\n{'=' * 55}")
    print(f"VALIDATING {name}")
    print(f"{'=' * 55}")

    total = 0
    invalid_json = 0
    invalid_graphs = 0
    duplicate_samples = 0
    duplicate_nodes = 0
    invalid_edges = 0
    count_mismatches = 0
    invalid_labels = 0
    syntax_errors = 0

    sample_ids = set()
    labels = Counter()

    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                invalid_json += 1
                continue

            total += 1

            sid = record.get("sample_id")
            if sid in sample_ids:
                duplicate_samples += 1
            sample_ids.add(sid)

            label = record.get("label")
            if label not in (0, 1):
                invalid_labels += 1
            else:
                labels[label] += 1

            graph = record.get("graph")
            if not isinstance(graph, dict):
                invalid_graphs += 1
                continue

            nodes = graph.get("nodes")
            edges = graph.get("edges")

            if not isinstance(nodes, list) or not isinstance(edges, list):
                invalid_graphs += 1
                continue

            node_ids = [
                node.get("id")
                for node in nodes
                if isinstance(node, dict)
            ]

            if len(node_ids) != len(nodes):
                invalid_graphs += 1
                continue

            id_set = set(node_ids)

            if len(id_set) != len(node_ids):
                duplicate_nodes += 1

            for edge in edges:
                if not isinstance(edge, dict):
                    invalid_edges += 1
                    continue

                if edge.get("source") not in id_set or edge.get("target") not in id_set:
                    invalid_edges += 1

            if (
                graph.get("node_count") != len(nodes)
                or graph.get("edge_count") != len(edges)
            ):
                count_mismatches += 1

            if graph.get("has_syntax_error") is True:
                syntax_errors += 1

    print("Expected records:", expected)
    print("Actual records:", total)
    print("Label distribution:", dict(labels))
    print("Syntax-error samples:", syntax_errors)
    print("Invalid JSON:", invalid_json)
    print("Invalid graphs:", invalid_graphs)
    print("Duplicate sample IDs:", duplicate_samples)
    print("Duplicate node IDs:", duplicate_nodes)
    print("Invalid edges:", invalid_edges)
    print("Count mismatches:", count_mismatches)
    print("Invalid labels:", invalid_labels)

    passed = (
        total == expected
        and invalid_json == 0
        and invalid_graphs == 0
        and duplicate_samples == 0
        and duplicate_nodes == 0
        and invalid_edges == 0
        and count_mismatches == 0
        and invalid_labels == 0
    )

    print("\nRESULT:", "PASS" if passed else "CHECK REQUIRED")
    return passed, total, syntax_errors


if __name__ == "__main__":
    results = []

    for name, (path, expected) in FILES.items():
        if not path.exists():
            print(f"\nFILE NOT FOUND: {path}")
            results.append(False)
            continue

        passed, total, errors = validate_file(name, path, expected)
        results.append(passed)

    print("\n" + "=" * 55)
    print("FINAL VALIDATION")
    print("=" * 55)
    print("Total records:", sum(
        expected for _, expected in FILES.values()
    ))
    print("All datasets passed:", all(results))
