
import json
import hashlib
from pathlib import Path
from collections import Counter

# -----------------------------------
# PROJECT PATHS
# -----------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "datasets" / "raw" / "devign"

OUTPUT_DIR = BASE_DIR / "datasets" / "processed" / "devign"

DATASET_FILE = RAW_DIR / "function.json"

SPLIT_NAMES = ["train", "valid", "test"]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# -----------------------------------
# LOAD ORIGINAL DATASET
# -----------------------------------

print("Loading Devign dataset...")

if not DATASET_FILE.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATASET_FILE}"
    )

with open(DATASET_FILE, "r", encoding="utf-8") as file:
    dataset = json.load(file)

if not isinstance(dataset, list):
    raise ValueError("Dataset must be a JSON list.")

print("Total original samples:", len(dataset))


# -----------------------------------
# VALIDATE ORIGINAL RECORDS
# -----------------------------------

required_fields = {
    "project", "commit_id", "target", "func"
}

print("\nValidating original records...")

for index, sample in enumerate(dataset):

    if not isinstance(sample, dict):
        raise ValueError(
            f"Sample {index} is not a dictionary."
        )

    missing = required_fields - sample.keys()

    if missing:
        raise ValueError(
            f"Sample {index} is missing fields: {missing}"
        )

    raw_label = sample["target"]

    if type(raw_label) is not int or raw_label not in (0, 1):
        raise ValueError(
            f"Invalid label at index {index}: {raw_label}"
        )

    code = sample["func"]

    if not isinstance(code, str) or not code.strip():
        raise ValueError(
            f"Empty or invalid code at index {index}"
        )

print("Original dataset validation successful.")


# -----------------------------------
# PROCESS EACH SPLIT
# -----------------------------------

used_indices = set()
all_splits = {}

# Track identical source code across splits.
# We report duplicates but do not automatically remove them.
code_hashes = {}

total_processed = 0

for split_name in SPLIT_NAMES:

    print(f"\nProcessing {split_name.upper()}...")

    split_file = RAW_DIR / f"{split_name}.txt"

    if not split_file.exists():
        raise FileNotFoundError(
            f"Split file not found: {split_file}"
        )

    with open(split_file, "r", encoding="utf-8") as file:

        indices = [
            int(line.strip())
            for line in file
            if line.strip()
        ]

    # Check duplicate indices
    if len(indices) != len(set(indices)):
        raise ValueError(
            f"Duplicate indices found in {split_name}"
        )

    # Check index validity
    invalid_indices = [
        i for i in indices
        if i < 0 or i >= len(dataset)
    ]

    if invalid_indices:
        raise ValueError(
            f"Invalid indices in {split_name}: "
            f"{invalid_indices[:10]}"
        )

    # Check overlap between splits
    overlap = used_indices.intersection(indices)

    if overlap:
        raise ValueError(
            f"Overlapping indices in {split_name}: "
            f"{list(overlap)[:10]}"
        )

    used_indices.update(indices)
    all_splits[split_name] = indices

    output_file = OUTPUT_DIR / f"{split_name}.jsonl"

    # Write to a temporary file first.
    # Replace the final file only after successful completion.
    temp_file = OUTPUT_DIR / f"{split_name}.jsonl.tmp"

    label_counts = Counter()
    code_lengths = []

    duplicate_code_count = 0
    written = 0

    try:

        with open(temp_file, "w", encoding="utf-8") as output:

            for index in indices:

                sample = dataset[index]

                code = sample["func"]
                label = sample["target"]

                # Strict label validation
                if type(label) is not int or label not in (0, 1):
                    raise ValueError(
                        f"Invalid label at index {index}: {label}"
                    )

                # Source code validation
                if not isinstance(code, str) or not code.strip():
                    raise ValueError(
                        f"Invalid code at index {index}"
                    )

                # Generate hash to identify identical source code
                code_hash = hashlib.sha256(
                    code.encode("utf-8")
                ).hexdigest()

                if code_hash in code_hashes:
                    previous_split = code_hashes[code_hash]

                    if previous_split != split_name:
                        duplicate_code_count += 1

                else:
                    code_hashes[code_hash] = split_name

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
                code_lengths.append(len(code))
                written += 1

        # Replace output only after successful writing
        temp_file.replace(output_file)

    except Exception:

        if temp_file.exists():
            temp_file.unlink()

        raise

    total_processed += written

    # Split summary
    print(f"\n{split_name.upper()} SUMMARY")

    print("Samples written:", written)
    print("Label distribution:", dict(label_counts))
    print("Label 0 count:", label_counts[0])
    print("Label 1 count:", label_counts[1])

    if code_lengths:
        print("Shortest code length:", min(code_lengths))
        print("Longest code length:", max(code_lengths))
        print(
            "Average code length:",
            round(sum(code_lengths) / len(code_lengths), 2)
        )

    print(
        "Identical code samples found in earlier splits:",
        duplicate_code_count
    )

    print("Saved to:", output_file)


# -----------------------------------
# CHECK DATASET COVERAGE
# -----------------------------------

all_indices = set(range(len(dataset)))

missing_indices = all_indices - used_indices

print("\nDATASET COVERAGE")

print("Original samples:", len(dataset))
print("Assigned samples:", len(used_indices))
print("Unassigned samples:", len(missing_indices))

if missing_indices:
    print("Some unassigned indices:", sorted(missing_indices)[:10])


# -----------------------------------
# FINAL SUMMARY
# -----------------------------------

print("\n" + "=" * 45)
print("PREPROCESSING COMPLETED")
print("=" * 45)

print("Total processed samples:", total_processed)

print("Train samples:", len(all_splits["train"]))
print("Validation samples:", len(all_splits["valid"]))
print("Test samples:", len(all_splits["test"]))

print("Output directory:", OUTPUT_DIR)

print("Original dataset was not modified.")
print("Original split indices were preserved.")
