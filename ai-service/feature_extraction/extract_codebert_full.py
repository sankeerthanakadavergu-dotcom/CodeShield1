
import json
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModel

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "datasets" / "processed" / "devign"

MODEL_NAME = "microsoft/codebert-base"

BATCH_SIZE = 4
MAX_LENGTH = 512

device = torch.device("cpu")

print("Loading CodeBERT...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModel.from_pretrained(
    MODEL_NAME,
    use_safetensors=True
)

model.to(device)
model.eval()

print("CodeBERT loaded successfully!")


def extract_embeddings(codes):

    inputs = tokenizer(
        codes,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=MAX_LENGTH
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        outputs = model(**inputs)

    attention_mask = inputs["attention_mask"].unsqueeze(-1)

    token_embeddings = outputs.last_hidden_state

    summed = (token_embeddings * attention_mask).sum(dim=1)

    token_count = attention_mask.sum(dim=1).clamp(min=1)

    embeddings = summed / token_count

    return embeddings.cpu()


def process_dataset(split):

    input_file = DATASET_DIR / f"{split}.jsonl"

    output_file = DATASET_DIR / f"{split}_codebert.pt"

    print(f"\nProcessing {split} dataset...")

    sample_ids = []
    labels = []
    all_embeddings = []

    batch_codes = []
    batch_ids = []
    batch_labels = []

    total = 0

    def process_batch():

        nonlocal total

        embeddings = extract_embeddings(batch_codes)

        all_embeddings.append(embeddings)

        sample_ids.extend(batch_ids)
        labels.extend(batch_labels)

        total += len(batch_codes)

        if total % 1000 == 0 or total == 4:
            print(f"Processed {total} samples...")

        batch_codes.clear()
        batch_ids.clear()
        batch_labels.clear()

    with open(input_file, "r", encoding="utf-8") as file:

        for line in file:

            if not line.strip():
                continue

            sample = json.loads(line)

            batch_codes.append(sample["code"])
            batch_ids.append(sample["sample_id"])
            batch_labels.append(sample["label"])

            if len(batch_codes) == BATCH_SIZE:
                process_batch()

        if batch_codes:
            process_batch()

    final_embeddings = torch.cat(all_embeddings, dim=0)

    torch.save(
        {
            "sample_ids": sample_ids,
            "labels": labels,
            "embeddings": final_embeddings
        },
        output_file
    )

    print(f"\n{split} extraction completed!")
    print("Total samples:", total)
    print("Embedding shape:", final_embeddings.shape)
    print("Saved to:", output_file)


if __name__ == "__main__":

    for split in ["train", "valid", "test"]:
        process_dataset(split)

    print("\nAll CodeBERT embeddings generated successfully!")
