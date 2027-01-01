
import json
import gzip
from pathlib import Path

import tree_sitter_c
from tree_sitter import Language, Parser


# ==========================================
# 1. PATH CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "datasets" / "processed" / "devign"

# All generated graphs will be stored on E drive
OUTPUT_DIR = Path(r"E:\CodeShield_Data\devign_ast")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. CONFIGURATION
# ==========================================

SPLITS = ["train", "valid", "test"]

# First run: process only 100 training records.
# Do not change this until the test succeeds.
MAX_SAMPLES = 100


# ==========================================
# 3. INITIALIZE C PARSER
# ==========================================

C_LANGUAGE = Language(tree_sitter_c.language())

parser = Parser(C_LANGUAGE)


# ==========================================
# 4. GENERATE AST GRAPH
# ==========================================

def generate_ast_graph(code):

    if not isinstance(code, str):
        raise TypeError("Code must be a string.")

    tree = parser.parse(code.encode("utf-8"))

    root = tree.root_node

    nodes = []
    edges = []

    def traverse(node, parent_id=None):

        node_id = len(nodes)

        nodes.append({
            "id": node_id,
            "type": node.type,
            "start_line": node.start_point.row + 1,
            "end_line": node.end_point.row + 1,
            "start_column": node.start_point.column,
            "end_column": node.end_point.column,
            "is_named": node.is_named
        })

        if parent_id is not None:

            edges.append({
                "source": parent_id,
                "target": node_id,
                "type": "AST_CHILD"
            })

        for child in node.children:
            traverse(child, node_id)

    traverse(root)

    return {
        "nodes": nodes,
        "edges": edges,
        "node_count": len(nodes),
        "edge_count": len(edges),
        "has_syntax_error": root.has_error
    }


# ==========================================
# 5. PROCESS DATASET
# ==========================================

def process_dataset(split, max_samples=None):

    input_file = DATASET_DIR / f"{split}.jsonl"

    output_file = OUTPUT_DIR / (
        f"{split}_ast_graphs_test{max_samples}.jsonl.gz"
        if max_samples is not None
        else f"{split}_ast_graphs.jsonl.gz"
    )

    if not input_file.exists():
        raise FileNotFoundError(input_file)

    total = 0
    syntax_errors = 0
    failed = 0
    total_nodes = 0
    total_edges = 0

    print(f"\nProcessing {split}...")
    print(f"Input:  {input_file}")
    print(f"Output: {output_file}")

    with open(input_file, "r", encoding="utf-8") as source, \
         gzip.open(output_file, "wt", encoding="utf-8") as output:

        for line_number, line in enumerate(source, start=1):

            if not line.strip():
                continue

            if max_samples is not None and total >= max_samples:
                break

            try:

                sample = json.loads(line)

                for field in ("sample_id", "label", "code"):
                    if field not in sample:
                        raise ValueError(
                            f"Missing field: {field}"
                        )

                code = sample["code"]
                label = sample["label"]

                if not isinstance(code, str):
                    raise ValueError("Invalid code field")

                if label not in (0, 1):
                    raise ValueError("Invalid label")

                graph = generate_ast_graph(code)

                if graph["has_syntax_error"]:
                    syntax_errors += 1

                total_nodes += graph["node_count"]
                total_edges += graph["edge_count"]

                result = {
                    "sample_id": sample["sample_id"],
                    "label": label,
                    "graph": graph
                }

                output.write(
                    json.dumps(result, separators=(",", ":")) + "\n"
                )

                total += 1

                if total % 25 == 0:
                    print(f"Processed {total} records...")

            except Exception as error:

                failed += 1

                print(
                    f"Failed at input line {line_number}: {error}"
                )

    compressed_size = output_file.stat().st_size / (1024 * 1024)

    print("\n========== SUMMARY ==========")
    print(f"Records processed: {total}")
    print(f"Syntax errors:     {syntax_errors}")
    print(f"Failed records:    {failed}")
    print(f"Total nodes:       {total_nodes}")
    print(f"Total edges:       {total_edges}")
    print(f"Compressed size:   {compressed_size:.2f} MB")
    print(f"Saved to:          {output_file}")

    return {
        "total": total,
        "failed": failed,
        "syntax_errors": syntax_errors,
        "size_mb": compressed_size
    }


# ==========================================
# 6. MAIN
# ==========================================

if __name__ == "__main__":

    print("CodeShield - Full AST Graph Generation")
    print("Storage location: E:\\CodeShield_Data\\devign_ast")

    all_results = []

    for split in SPLITS:

        result = process_dataset(
            split=split,
            max_samples=None
        )

        all_results.append(result)

    print("\n========== FINAL SUMMARY ==========")

    for result in all_results:

        print(
            f"{result['total']} records processed, "
            f"{result['failed']} failures, "
            f"{result['syntax_errors']} syntax-error samples"
        )

    print("\nFull AST generation completed.")