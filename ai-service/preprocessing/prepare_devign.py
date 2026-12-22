
import json
from pathlib import Path
from collections import Counter

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "datasets" / "raw" / "devign"
OUTPUT_DIR = BASE_DIR / "datasets" / "processed" / "devign"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load original dataset
print("Loading Devign dataset...")

with open(RAW_DIR / "function.json", "r", encoding="utf-8") as file:
    dataset = json.load(file)

print("Total original samples:", len(dataset))

# Check required fields
required_fields = {"project", "commit_id", "target", "func"}

for index, sample in enumerate(dataset):
    missing = required_fields - sample.keys()

    if missing:
        raise ValueError(
            f"Sample {index} is missing fields: {missing}"
        )

# Prepare each split
all_splits = {}
used_indices = set()

for split_name in ["train", "valid", "test"]:

    split_file = RAW_DIR / f"{split_name}.txt"

    with open(split_file, "r", encoding="utf-8") as file:
        indices = [
            int(line.strip())
            for line in file
            if line.strip()
        ]

    # Validate indices
    if len(indices) != len(set(indices)):
        raise ValueError(f"Duplicate indices found in {split_name}")

    if any(i < 0 or i >= len(dataset) for i in indices):
        raise ValueError(f"Invalid index found in {split_name}")

    overlap = used_indices.intersection(indices)

    if overlap:
        raise ValueError(f"Overlapping indices found in {split_name}")

    used_indices.update(indices)

    all_splits[split_name] = indices

    output_file = OUTPUT_DIR / f"{split_name}.jsonl"

    label_counts = Counter()
    written = 0

    with open(output_file, "w", encoding="utf-8") as output:

        for index in indices:
            sample = dataset[index]

            code = sample["func"]
            label = int(sample["target"])

            if label not in (0, 1):
                raise ValueError(
                    f"Unexpected label {label} at index {index}"
                )

            if not isinstance(code, str) or not code.strip():
                raise ValueError(
                    f"Empty or invalid code at index {index}"
                )

            # Preserve original information
            processed_sample = {
                "sample_id": index,
                "project": sample["project"],
                "commit_id": sample["commit_id"],
                "code": code,
                "label": label
            }

            output.write(
                json.dumps(processed_sample) + "\n"
            )

            label_counts[label] += 1
            written += 1

    print(f"\n{split_name.upper()} PREPROCESSING")
    print("Samples written:", written)
    print("Secure samples:", label_counts[0])
    print("Vulnerable samples:", label_counts[1])
    print("Saved to:", output_file)

print("\nPREPROCESSING COMPLETED")
print("Total processed:", sum(len(v) for v in all_splits.values()))
print("Output directory:", OUTPUT_DIR)
print("Original dataset was not modified.")
