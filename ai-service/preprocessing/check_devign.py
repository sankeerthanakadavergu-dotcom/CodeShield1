
import json
from pathlib import Path
from collections import Counter

# -----------------------------------
# PROJECT PATHS
# -----------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "datasets" / "raw" / "devign"

DATASET_FILE = RAW_DIR / "function.json"

SPLIT_NAMES = ["train", "valid", "test"]


# -----------------------------------
# LOAD DATASET
# -----------------------------------

print("Loading Devign dataset...")

if not DATASET_FILE.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATASET_FILE}"
    )

with open(DATASET_FILE, "r", encoding="utf-8") as file:
    data = json.load(file)

if not isinstance(data, list):
    raise ValueError("Dataset must be a JSON list.")

print("Total original samples:", len(data))


# -----------------------------------
# VALIDATE DATASET RECORDS
# -----------------------------------

required_fields = {
    "project", "commit_id", "target", "func"
}

print("\nCHECKING DATASET RECORDS")

for index, sample in enumerate(data):

    if not isinstance(sample, dict):
        raise ValueError(
            f"Sample {index} is not a dictionary."
        )

    missing = required_fields - sample.keys()

    if missing:
        raise ValueError(
            f"Sample {index} missing fields: {missing}"
        )

    label = sample["target"]

    if type(label) is not int or label not in (0, 1):
        raise ValueError(
            f"Invalid label at sample {index}: {label}"
        )

    code = sample["func"]

    if not isinstance(code, str) or not code.strip():
        raise ValueError(
            f"Invalid or empty code at sample {index}"
        )

print("All dataset records passed basic validation.")


# -----------------------------------
# CHECK TRAIN, VALID AND TEST SPLITS
# -----------------------------------

splits = {}
used_indices = set()

for name in SPLIT_NAMES:

    split_file = RAW_DIR / f"{name}.txt"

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

    splits[name] = indices

    # Check duplicate indices
    duplicate_count = len(indices) - len(set(indices))

    # Check valid indices
    invalid_indices = [
        i for i in indices
        if i < 0 or i >= len(data)
    ]

    valid_indices = [
        i for i in indices
        if 0 <= i < len(data)
    ]

    # Count labels only for valid indices
    labels = Counter(
        data[i]["target"] for i in valid_indices
    )

    # Check overlap with previously processed splits
    overlap = used_indices.intersection(indices)

    print(f"\n{name.upper()} DATASET")

    print("Total samples:", len(indices))
    print("Unique indices:", len(set(indices)))
    print("Duplicate indices:", duplicate_count)
    print("Valid indices:", len(valid_indices))
    print("Invalid indices:", invalid_indices)
    print("Label distribution:", dict(labels))
    print("Overlap with previous splits:", len(overlap))

    if duplicate_count:
        raise ValueError(
            f"Duplicate indices found in {name}"
        )

    if invalid_indices:
        raise ValueError(
            f"Invalid indices found in {name}: {invalid_indices[:10]}"
        )

    if overlap:
        raise ValueError(
            f"Split overlap found in {name}: {list(overlap)[:10]}"
        )

    used_indices.update(indices)


# -----------------------------------
# CHECK SPLIT OVERLAP
# -----------------------------------

print("\nSPLIT OVERLAP CHECK")

print(
    "Train-valid:",
    len(set(splits["train"]) & set(splits["valid"]))
)

print(
    "Train-test:",
    len(set(splits["train"]) & set(splits["test"]))
)

print(
    "Valid-test:",
    len(set(splits["valid"]) & set(splits["test"]))
)


# -----------------------------------
# CHECK DATASET COVERAGE
# -----------------------------------

all_indices = set(range(len(data)))

missing_indices = all_indices - used_indices

print("\nDATASET COVERAGE")

print("Assigned samples:", len(used_indices))
print("Unassigned samples:", len(missing_indices))

if missing_indices:
    print("Some unassigned indices:", sorted(missing_indices)[:10])

print("\nDATASET VALIDATION COMPLETED")
