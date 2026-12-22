
import json
from collections import Counter

# Load Devign dataset
with open("datasets/raw/devign/function.json", "r", encoding="utf-8") as f:
    data = json.load(f)

splits = {}

for name in ["train", "valid", "test"]:
    path = f"datasets/raw/devign/{name}.txt"

    with open(path, "r", encoding="utf-8") as f:
        indices = [int(line.strip()) for line in f if line.strip()]

    splits[name] = indices

    labels = Counter(data[i]["target"] for i in indices)

    print(f"\n{name.upper()} DATASET")
    print("Total samples:", len(indices))
    print("Unique indices:", len(set(indices)))
    print("Label distribution:", labels)
    print("Valid indices:", all(0 <= i < len(data) for i in indices))

print("\nSPLIT OVERLAP CHECK")

print("Train-valid:", len(set(splits["train"]) & set(splits["valid"])))
print("Train-test:", len(set(splits["train"]) & set(splits["test"])))
print("Valid-test:", len(set(splits["valid"]) & set(splits["test"])))
