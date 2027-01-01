
import os

# Limit native CPU threading before importing PyTorch.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import json
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_DIR = BASE_DIR / "datasets" / "processed" / "devign"

OUTPUT_DIR = INPUT_DIR / "codebert"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "microsoft/codebert-base"

MAX_LENGTH = 512
BATCH_SIZE = 1

# Save checkpoint after every 50 newly processed samples.
SAVE_EVERY = 50

DEVICE = torch.device("cpu")

SPLITS = {
    "train": "train.jsonl",
    "valid": "valid.jsonl",
    "test": "test.jsonl"
}


# ============================================================
# CPU SETTINGS
# ============================================================

torch.set_num_threads(1)

try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass


# ============================================================
# ATOMIC SAVE
# ============================================================

def atomic_save(data, path):

    path = Path(path)

    temporary_path = path.with_name(path.name + ".tmp")

    torch.save(data, temporary_path)

    os.replace(temporary_path, path)


# ============================================================
# LOAD MODEL
# ============================================================

def load_model():

    print("\nLoading CodeBERT tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    print("Loading CodeBERT model...")

    model = AutoModel.from_pretrained(
        MODEL_NAME,
        use_safetensors=True
    )

    model.to(DEVICE)
    model.eval()

    print("CodeBERT loaded successfully!")
    print("Device:", DEVICE)
    print("CPU threads:", torch.get_num_threads())
    print("Hidden size:", model.config.hidden_size)

    return tokenizer, model


# ============================================================
# LOAD DATASET
# ============================================================

def load_dataset(file_path):

    samples = []

    print("\nLoading dataset:", file_path.name)

    with open(file_path, "r", encoding="utf-8") as file:

        for line in file:

            if not line.strip():
                continue

            sample = json.loads(line)

            samples.append({
                "sample_id": sample["sample_id"],
                "label": sample["label"],
                "code": sample["code"]
            })

    print("Samples loaded:", len(samples))

    return samples


# ============================================================
# EXTRACT ONE SAMPLE
# ============================================================

def extract_embedding(code, tokenizer, model):

    inputs = tokenizer(
        code,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LENGTH
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.inference_mode():

        outputs = model(**inputs)

        token_embeddings = outputs.last_hidden_state

        attention_mask = inputs["attention_mask"].unsqueeze(-1)

        masked_embeddings = (
            token_embeddings * attention_mask
        )

        summed_embeddings = masked_embeddings.sum(dim=1)

        token_counts = attention_mask.sum(dim=1).clamp(min=1)

        embedding = summed_embeddings / token_counts

    return embedding.squeeze(0).cpu()


# ============================================================
# SAVE CHECKPOINT
# ============================================================

def save_checkpoint(
    checkpoint_path,
    processed,
    sample_ids,
    labels,
    embeddings
):

    checkpoint = {
        "processed": processed,
        "sample_ids": sample_ids,
        "labels": labels,
        "embeddings": embeddings[:processed].clone()
    }

    atomic_save(checkpoint, checkpoint_path)


# ============================================================
# PROCESS DATASET SPLIT
# ============================================================

def process_split(split_name, input_file, tokenizer, model):

    print("\n" + "=" * 60)
    print("PROCESSING:", split_name.upper())
    print("=" * 60)

    input_path = INPUT_DIR / input_file

    output_path = OUTPUT_DIR / f"{split_name}_embeddings.pt"

    checkpoint_path = OUTPUT_DIR / f"{split_name}_checkpoint.pt"

    samples = load_dataset(input_path)

    total_samples = len(samples)

    if total_samples == 0:
        raise ValueError(f"{split_name} dataset is empty")

    hidden_size = model.config.hidden_size

    # --------------------------------------------------------
    # LOAD EXISTING CHECKPOINT
    # --------------------------------------------------------

    if checkpoint_path.exists():

        print("\nCheckpoint found. Loading previous progress...")

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True
        )

        start_index = checkpoint["processed"]

        sample_ids = checkpoint["sample_ids"]

        labels = checkpoint["labels"]

        old_embeddings = checkpoint["embeddings"]

        if not (
            len(old_embeddings)
            == len(sample_ids)
            == len(labels)
            == start_index
        ):
            raise ValueError("Checkpoint data is inconsistent")

        if start_index > total_samples:
            raise ValueError("Checkpoint exceeds dataset size")

        if old_embeddings.shape != (start_index, hidden_size):
            raise ValueError("Checkpoint embedding shape is invalid")

        for i in range(start_index):

            if (
                sample_ids[i] != samples[i]["sample_id"]
                or labels[i] != samples[i]["label"]
            ):
                raise ValueError(
                    "Checkpoint does not match the input dataset"
                )

        print("Resuming from sample:", start_index)

    else:

        start_index = 0

        sample_ids = []

        labels = []

        old_embeddings = torch.empty(
            (0, hidden_size),
            dtype=torch.float32
        )

        print("No previous checkpoint found.")

    # --------------------------------------------------------
    # PREALLOCATE EMBEDDING STORAGE
    # --------------------------------------------------------

    embeddings = torch.empty(
        (total_samples, hidden_size),
        dtype=torch.float32
    )

    if start_index > 0:

        embeddings[:start_index].copy_(old_embeddings)

        del old_embeddings

    processed = start_index

    # --------------------------------------------------------
    # EXTRACTION
    # --------------------------------------------------------

    if processed < total_samples:

        progress = tqdm(
            range(start_index, total_samples),
            desc=f"Extracting {split_name}",
            unit="sample"
        )

        for index in progress:

            sample = samples[index]

            embedding = extract_embedding(
                sample["code"],
                tokenizer,
                model
            )

            embeddings[index].copy_(embedding)

            sample_ids.append(sample["sample_id"])

            labels.append(sample["label"])

            processed += 1

            progress.set_postfix(
                processed=processed,
                remaining=total_samples - processed
            )

            # Save after a group of samples.
            if (
                processed % SAVE_EVERY == 0
                or processed == total_samples
            ):

                save_checkpoint(
                    checkpoint_path,
                    processed,
                    sample_ids,
                    labels,
                    embeddings
                )

                progress.set_postfix(
                    processed=processed,
                    checkpoint="saved"
                )

    # --------------------------------------------------------
    # FINAL VALIDATION
    # --------------------------------------------------------

    if processed != total_samples:
        raise ValueError("Processing count mismatch")

    if len(sample_ids) != total_samples:
        raise ValueError("Sample ID count mismatch")

    if len(labels) != total_samples:
        raise ValueError("Label count mismatch")

    if not torch.isfinite(embeddings).all():
        raise ValueError("Non-finite embeddings detected")

    # --------------------------------------------------------
    # SAVE FINAL EMBEDDINGS
    # --------------------------------------------------------

    result = {
        "sample_ids": sample_ids,
        "labels": torch.tensor(labels, dtype=torch.long),
        "embeddings": embeddings,
        "model_name": MODEL_NAME,
        "max_length": MAX_LENGTH,
        "embedding_dimension": hidden_size
    }

    atomic_save(result, output_path)

    print("\nCompleted:", split_name.upper())
    print("Samples:", total_samples)
    print("Embedding shape:", tuple(embeddings.shape))
    print("Saved to:", output_path)

    # Remove checkpoint only after final output is saved.
    if checkpoint_path.exists():
        checkpoint_path.unlink()

    return total_samples


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("CODESHIELD - CODEBERT FEATURE EXTRACTION")
    print("=" * 60)

    tokenizer, model = load_model()

    total_samples = 0

    for split_name, input_file in SPLITS.items():

        count = process_split(
            split_name,
            input_file,
            tokenizer,
            model
        )

        total_samples += count

    print("\n" + "=" * 60)
    print("CODEBERT EXTRACTION COMPLETED")
    print("=" * 60)

    print("Total samples processed:", total_samples)

    print("Output directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
