
import gzip
import json
import hashlib
from pathlib import Path

import torch
from torch.utils.data import IterableDataset
from torch_geometric.data import Data


# ============================================================
# 1. CONFIGURATION
# ============================================================

GRAPH_DIR = Path(r"E:\CodeShield_Data\devign_ast")

BASE_DIR = Path(__file__).resolve().parent.parent

CODEBERT_DIR = (
    BASE_DIR
    / "datasets"
    / "processed"
    / "devign"
    / "codebert"
)

SPLIT_FILES = {
    "train": "train_ast_graphs.jsonl.gz",
    "valid": "valid_ast_graphs.jsonl.gz",
    "test": "test_ast_graphs.jsonl.gz"
}

NODE_TYPE_VOCAB_SIZE = 4096
CODEBERT_DIM = 768


# ============================================================
# 2. NODE TYPE ENCODING
# ============================================================

def encode_node_type(node_type):

    if not isinstance(node_type, str):
        raise ValueError("Invalid AST node type")

    hashed = hashlib.blake2b(
        node_type.encode("utf-8"),
        digest_size=8
    ).digest()

    return int.from_bytes(
        hashed,
        "big"
    ) % NODE_TYPE_VOCAB_SIZE


# ============================================================
# 3. CONVERT GRAPH TO PYTORCH GEOMETRIC
# ============================================================

def convert_to_pyg(record):

    sample_id = str(record["sample_id"])
    label = int(record["label"])
    graph = record["graph"]

    nodes = graph["nodes"]
    edges = graph["edges"]

    if label not in (0, 1):
        raise ValueError(f"Invalid label: {label}")

    if not nodes:
        raise ValueError(f"Empty graph: {sample_id}")

    node_features = [
        encode_node_type(node["type"])
        for node in nodes
    ]

    x = torch.tensor(
        node_features,
        dtype=torch.long
    )

    edge_pairs = []

    for edge in edges:

        source = edge["source"]
        target = edge["target"]

        if not (0 <= source < len(nodes)):
            raise ValueError("Invalid edge source")

        if not (0 <= target < len(nodes)):
            raise ValueError("Invalid edge target")

        edge_pairs.append([source, target])

    if edge_pairs:

        edge_index = torch.tensor(
            edge_pairs,
            dtype=torch.long
        ).t().contiguous()

    else:

        edge_index = torch.empty(
            (2, 0),
            dtype=torch.long
        )

    data = Data(
        x=x,
        edge_index=edge_index,
        y=torch.tensor([label], dtype=torch.long)
    )

    data.sample_id = sample_id

    data.has_syntax_error = bool(
        graph.get("has_syntax_error", False)
    )

    return data


# ============================================================
# 4. ORIGINAL AST GRAPH DATASET
# ============================================================

class ASTGraphDataset(IterableDataset):

    def __init__(self, split):

        super().__init__()

        if split not in SPLIT_FILES:
            raise ValueError(f"Unknown split: {split}")

        self.split = split

        self.graph_file = (
            GRAPH_DIR / SPLIT_FILES[split]
        )

        if not self.graph_file.exists():
            raise FileNotFoundError(
                f"AST graph file not found: {self.graph_file}"
            )

    def __iter__(self):

        with gzip.open(
            self.graph_file,
            "rt",
            encoding="utf-8"
        ) as file:

            for line_number, line in enumerate(file, start=1):

                if not line.strip():
                    continue

                try:

                    record = json.loads(line)

                    yield convert_to_pyg(record)

                except Exception as error:

                    raise ValueError(
                        f"Error in {self.split} graph "
                        f"at line {line_number}: {error}"
                    ) from error


# ============================================================
# 5. HYBRID AST + CODEBERT DATASET
# ============================================================

class HybridASTGraphDataset(IterableDataset):

    def __init__(self, split):

        super().__init__()

        if split not in SPLIT_FILES:
            raise ValueError(f"Unknown split: {split}")

        self.split = split

        self.graph_file = (
            GRAPH_DIR / SPLIT_FILES[split]
        )

        self.embedding_file = (
            CODEBERT_DIR / f"{split}_embeddings.pt"
        )

        if not self.graph_file.exists():
            raise FileNotFoundError(self.graph_file)

        if not self.embedding_file.exists():
            raise FileNotFoundError(
                f"CodeBERT embeddings not available: "
                f"{self.embedding_file}"
            )

        print(f"Loading {split} CodeBERT embeddings...")

        saved = torch.load(
            self.embedding_file,
            map_location="cpu",
            weights_only=True
        )

        self.embeddings = saved["embeddings"]

        self.sample_ids = saved["sample_ids"]

        self.labels = saved["labels"]

        if self.embeddings.ndim != 2:
            raise ValueError("Invalid embedding dimensions")

        if self.embeddings.shape[1] != CODEBERT_DIM:
            raise ValueError("Unexpected CodeBERT dimension")

        if not (
            len(self.sample_ids)
            == len(self.labels)
            == len(self.embeddings)
        ):
            raise ValueError("Embedding metadata mismatch")

        if not torch.isfinite(self.embeddings).all():
            raise ValueError("Non-finite CodeBERT embeddings")

        # Map sample IDs to their embedding positions.
        self.embedding_index = {}

        for index, sample_id in enumerate(self.sample_ids):

            key = str(sample_id)

            if key in self.embedding_index:
                raise ValueError(
                    f"Duplicate embedding sample ID: {key}"
                )

            self.embedding_index[key] = index

        print(
            f"Loaded {len(self.sample_ids)} "
            f"CodeBERT embeddings."
        )

    def __iter__(self):

        with gzip.open(
            self.graph_file,
            "rt",
            encoding="utf-8"
        ) as file:

            for line_number, line in enumerate(file, start=1):

                if not line.strip():
                    continue

                try:

                    record = json.loads(line)

                    graph_data = convert_to_pyg(record)

                    sample_id = graph_data.sample_id

                    if sample_id not in self.embedding_index:
                        raise ValueError(
                            f"Missing embedding for {sample_id}"
                        )

                    embedding_index = (
                        self.embedding_index[sample_id]
                    )

                    embedding_label = int(
                        self.labels[embedding_index].item()
                    )

                    graph_label = int(
                        graph_data.y.item()
                    )

                    if graph_label != embedding_label:
                        raise ValueError(
                            f"Label mismatch for sample {sample_id}"
                        )

                    # Shape [1, 768] allows PyG to batch
                    # graph-level embeddings into [B, 768].
                    graph_data.codebert_embedding = (
                        self.embeddings[
                            embedding_index
                        ].unsqueeze(0)
                    )

                    yield graph_data

                except Exception as error:

                    raise ValueError(
                        f"Error in hybrid {self.split} dataset "
                        f"at line {line_number}: {error}"
                    ) from error


# ============================================================
# 6. BASIC AST LOADER TEST
# ============================================================

if __name__ == "__main__":

    print("CodeShield AST Graph Loader")
    print("=" * 45)

    dataset = ASTGraphDataset("train")

    for index, graph in enumerate(dataset):

        print(f"\nSample: {graph.sample_id}")
        print("Label:", graph.y.item())
        print("Node features:", graph.x.shape)
        print("Edge index:", graph.edge_index.shape)
        print("Syntax error:", graph.has_syntax_error)

        if index == 2:
            break

    print("\nAST graph loader test completed!")
