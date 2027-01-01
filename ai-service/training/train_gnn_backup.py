
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)


# =====================================================
# 1. PROJECT CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(BASE_DIR))

from feature_extraction.ast_graph_loader import ASTGraphDataset
from models.gnn_model import CodeShieldGNN


# =====================================================
# 2. TRAINING CONFIGURATION
# =====================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BATCH_SIZE = 1

EPOCHS = 10

LEARNING_RATE = 0.001

WEIGHT_DECAY = 0.0001

NUM_THREADS = 4

# Start with a small experiment.
# Change RUN_MODE to "full" after the experiment passes.
RUN_MODE = "smoke"

SMOKE_TRAIN_BATCHES = 20
SMOKE_VALID_BATCHES = 10

# Resume only when deliberately continuing a previous
# full training run.
RESUME = False

MODEL_DIR = BASE_DIR / "checkpoints"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

BEST_MODEL_PATH = MODEL_DIR / "best_gnn_model.pt"
LAST_CHECKPOINT_PATH = MODEL_DIR / "last_gnn_checkpoint.pt"
SMOKE_MODEL_PATH = MODEL_DIR / "smoke_test_model.pt"


# =====================================================
# 3. CPU / GPU CONFIGURATION
# =====================================================

if DEVICE.type == "cpu":
    torch.set_num_threads(NUM_THREADS)

print("Device:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("Running in CPU mode")


# =====================================================
# 4. DATA LOADER
# =====================================================

def create_loader(split):

    dataset = ASTGraphDataset(split)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda")
    )

    return loader


# =====================================================
# 5. METRICS
# =====================================================

def calculate_metrics(actual, predicted, probabilities):

    accuracy = accuracy_score(actual, predicted)

    precision = precision_score(
        actual,
        predicted,
        zero_division=0
    )

    recall = recall_score(
        actual,
        predicted,
        zero_division=0
    )

    f1 = f1_score(
        actual,
        predicted,
        zero_division=0
    )

    try:
        auc = roc_auc_score(actual, probabilities)
    except ValueError:
        auc = float("nan")

    return accuracy, precision, recall, f1, auc


# =====================================================
# 6. EVALUATION
# =====================================================

def evaluate(model, loader, criterion, max_batches=None):

    model.eval()

    total_loss = 0.0
    batches = 0

    actual = []
    predicted = []
    probabilities = []

    with torch.no_grad():

        for batch in loader:

            if max_batches is not None and batches >= max_batches:
                break

            batch = batch.to(DEVICE)

            outputs = model(batch)

            labels = batch.y.view(-1)

            loss = criterion(outputs, labels)

            total_loss += loss.item()
            batches += 1

            probs = torch.softmax(outputs, dim=1)[:, 1]

            predictions = outputs.argmax(dim=1)

            actual.extend(labels.cpu().tolist())
            predicted.extend(predictions.cpu().tolist())
            probabilities.extend(probs.cpu().tolist())

    if batches == 0:
        raise RuntimeError("No validation graphs were processed.")

    metrics = calculate_metrics(
        actual,
        predicted,
        probabilities
    )

    return total_loss / batches, metrics


# =====================================================
# 7. TRAIN ONE EPOCH
# =====================================================

def train_one_epoch(model, loader, optimizer, criterion,
                    epoch, max_batches=None):

    model.train()

    total_loss = 0.0
    batches = 0

    start_time = time.time()

    for batch in loader:

        if max_batches is not None and batches >= max_batches:
            break

        batch = batch.to(DEVICE)

        optimizer.zero_grad(set_to_none=True)

        outputs = model(batch)

        labels = batch.y.view(-1)

        loss = criterion(outputs, labels)

        if not torch.isfinite(loss):
            raise RuntimeError(
                f"Non-finite training loss at epoch {epoch}, "
                f"batch {batches + 1}"
            )

        loss.backward()

        # Prevent excessively large gradients.
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        total_loss += loss.item()
        batches += 1

        if batches % 10 == 0:
            print(
                f"Epoch {epoch} | "
                f"Processed batches: {batches} | "
                f"Current loss: {loss.item():.4f}"
            )

    if batches == 0:
        raise RuntimeError("No training graphs were processed.")

    elapsed = time.time() - start_time

    return total_loss / batches, batches, elapsed


# =====================================================
# 8. SAVE CHECKPOINT
# =====================================================

def save_checkpoint(path, model, optimizer, scheduler,
                    epoch, best_f1):

    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_f1": best_f1
        },
        path
    )


# =====================================================
# 9. MAIN
# =====================================================

def main():

    print("\n======================================")
    print("       CODESHIELD GNN TRAINING")
    print("======================================")

    print("Run mode:", RUN_MODE)
    print("Batch size:", BATCH_SIZE)
    print("Epochs:", EPOCHS)

    if RUN_MODE not in ("smoke", "full"):
        raise ValueError("RUN_MODE must be 'smoke' or 'full'.")

    if RUN_MODE == "smoke":
        train_limit = SMOKE_TRAIN_BATCHES
        valid_limit = SMOKE_VALID_BATCHES
    else:
        train_limit = None
        valid_limit = None

    print("\nLoading graph datasets...")

    train_loader = create_loader("train")
    valid_loader = create_loader("valid")

    model = CodeShieldGNN().to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2
    )

    start_epoch = 1
    best_f1 = -1.0

    # Resume is supported for full training only.
    if RESUME and RUN_MODE == "full":

        if LAST_CHECKPOINT_PATH.exists():

            checkpoint = torch.load(
                LAST_CHECKPOINT_PATH,
                map_location=DEVICE,
                weights_only=True
            )

            model.load_state_dict(
                checkpoint["model_state_dict"]
            )

            optimizer.load_state_dict(
                checkpoint["optimizer_state_dict"]
            )

            scheduler.load_state_dict(
                checkpoint["scheduler_state_dict"]
            )

            start_epoch = checkpoint["epoch"] + 1
            best_f1 = checkpoint["best_f1"]

            print("Resuming from epoch:", start_epoch)

        else:
            print("No previous checkpoint found. Starting fresh.")

    # =================================================
    # TRAINING LOOP
    # =================================================

    for epoch in range(start_epoch, EPOCHS + 1):

        print("\n--------------------------------------")
        print(f"Epoch {epoch}/{EPOCHS}")
        print("--------------------------------------")

        train_loss, train_batches, elapsed = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            epoch,
            train_limit
        )

        val_loss, metrics = evaluate(
            model,
            valid_loader,
            criterion,
            valid_limit
        )

        accuracy, precision, recall, f1, auc = metrics

        scheduler.step(f1)

        print("\nEpoch results:")
        print(f"Training batches : {train_batches}")
        print(f"Training loss    : {train_loss:.4f}")
        print(f"Validation loss  : {val_loss:.4f}")
        print(f"Accuracy         : {accuracy:.4f}")
        print(f"Precision        : {precision:.4f}")
        print(f"Recall           : {recall:.4f}")
        print(f"F1 score         : {f1:.4f}")
        print(f"ROC-AUC          : {auc:.4f}")
        print(f"Time             : {elapsed:.2f} seconds")

        # Smoke-test model is saved separately.
        if RUN_MODE == "smoke":

            torch.save(
                model.state_dict(),
                SMOKE_MODEL_PATH
            )

            print("\nSmoke-test model saved.")

        else:

            if f1 > best_f1:

                best_f1 = f1

                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "best_f1": best_f1
                    },
                    BEST_MODEL_PATH
                )

                print("Best model saved!")

            save_checkpoint(
                LAST_CHECKPOINT_PATH,
                model,
                optimizer,
                scheduler,
                epoch,
                best_f1
            )

            print("Training checkpoint saved.")

    print("\n======================================")
    print("       TRAINING FINISHED")
    print("======================================")

    if RUN_MODE == "smoke":
        print("Small training experiment completed.")
        print("Smoke model:", SMOKE_MODEL_PATH)
        print("Run full training only after reviewing results.")

    else:
        print("Best validation F1:", best_f1)
        print("Best model:", BEST_MODEL_PATH)


if __name__ == "__main__":
    main()
