
import json
from pathlib import Path
from tree_sitter import Parser
from tree_sitter_language_pack import get_language

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "datasets" / "processed" / "devign"

parser = Parser(get_language("c"))


def generate_ast_graph(code):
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
            "end_line": node.end_point.row + 1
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
        "has_syntax_error": root.has_error
    }


def process_dataset(split):
    input_file = DATASET_DIR / f"{split}.jsonl"
    output_file = DATASET_DIR / f"{split}_ast_graphs.jsonl"

    total = 0
    errors = 0

    print(f"\nProcessing {split} dataset...")

    with open(input_file, "r", encoding="utf-8") as source, \
         open(output_file, "w", encoding="utf-8") as output:

        for line in source:
            if not line.strip():
                continue

            sample = json.loads(line)
            graph = generate_ast_graph(sample["code"])

            if graph["has_syntax_error"]:
                errors += 1

            result = {
                "sample_id": sample["sample_id"],
                "label": sample["label"],
                "graph": graph
            }

            output.write(json.dumps(result) + "\n")
            total += 1

            if total % 1000 == 0:
                print(f"Processed {total} samples...")

    print(f"Completed: {split}")
    print(f"Total samples: {total}")
    print(f"Syntax errors: {errors}")
    print(f"Saved: {output_file}")


if __name__ == "__main__":
    for split in ["train", "valid", "test"]:
        process_dataset(split)

    print("\nAll AST graphs generated successfully!")
