
import json
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModel

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "datasets" / "processed" /
    "devign" / "train.jsonl"
)

OUTPUT_FILE = (
    BASE_DIR / "datasets" / "processed" /
    "devign" / "codebert_sample.pt"
)

MODEL_NAME = "microsoft/codebert-base"

print("Loading CodeBERT tokenizer and model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(
    MODEL_NAME,
    use_safetensors=True
)

device = torch.device("cpu")
model.to(device)
model.eval()

print("CodeBERT loaded successfully!")


def extract_embedding(code):

    inputs = tokenizer(
        code,
        return_tensors="pt",
        truncation=True,
        padding="max_length",
        max_length=512
    )

    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    attention_mask = inputs["attention_mask"].unsqueeze(-1)

    token_embeddings = outputs.last_hidden_state

    summed = (token_embeddings * attention_mask).sum(dim=1)
    token_count = attention_mask.sum(dim=1).clamp(min=1)

    embedding = summed / token_count

    return embedding.squeeze(0).cpu()


def main():

    embeddings = []
    labels = []
    sample_ids = []

    print("Extracting embeddings from five samples...")

    with open(INPUT_FILE, "r", encoding="utf-8") as file:

        for line in file:

            if not line.strip():
                continue

            sample = json.loads(line)

            embedding = extract_embedding(sample["code"])

            embeddings.append(embedding)
            labels.append(sample["label"])
            sample_ids.append(sample["sample_id"])

            print(
                f"Processed sample {sample['sample_id']} "
                f"| Embedding shape: {embedding.shape}"
            )

            if len(embeddings) == 5:
                break

    torch.save(
        {
            "sample_ids": sample_ids,
            "labels": labels,
            "embeddings": torch.stack(embeddings)
        },
        OUTPUT_FILE
    )

    print("\nCodeBERT feature extraction completed!")
    print("Final embedding shape:", torch.stack(embeddings).shape)
    print("Saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
