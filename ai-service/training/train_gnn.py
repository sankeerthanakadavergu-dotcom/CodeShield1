
import sys
import os
import time
import random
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
# 1. PROJECT PATHS
# =====================================================

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from feature_extraction.ast_graph_loader import ASTGraphDataset
from models.gnn_model import CodeShieldGNN


# =====================================================
# 2. CONFIGURATION
# =====================================================

SEED = 42

RUN_MODE = "smoke"  # smoke or full

SMOKE_TRAIN_BATCHES = 3
SMOKE_VALID_BATCHES = 2

EPOCHS = 10
BATCH_SIZE = 1

LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001

NUM_THREADS = 2
PATIENCE = 3

USE_CLASS_WEIGHTS = True

# Class 0 and class 1 counts in training dataset
CLASS_COUNTS = [11836, 10018]

# Only applies to full training
RESUME = True

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MODEL_DIR = BASE_DIR / "checkpoints"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

BEST_MODEL_PATH = MODEL_DIR / "best_gnn_model.pt"
LAST_CHECKPOINT_PATH = MODEL_DIR / "last_gnn_checkpoint.pt"
SMOKE_MODEL_PATH = MODEL_DIR / "smoke_test_model.pt"


# =====================================================
# 3. REPRODUCIBILITY
# =====================================================

def set_seed(seed):

    random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(SEED)

if DEVICE.type == "cpu":
    torch.set_num_threads(NUM_THREADS)


# =====================================================
# 4. DATA LOADERS
# =====================================================

def create_loader(split):

    dataset = ASTGraphDataset(split)

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=False
    )


# =====================================================
# 5. LOSS FUNCTION
# =====================================================

def create_criterion():

    if USE_CLASS_WEIGHTS:

        total = sum(CLASS_COUNTS)

        weights = [
            total / (2 * count)
            for count in CLASS_COUNTS
        ]

        weights = torch.tensor(
            weights,
            dtype=torch.float32,
            device=DEVICE
        )

        print("Class weights:", weights.tolist())

        return nn.CrossEntropyLoss(weight=weights)

    return nn.CrossEntropyLoss()


# =====================================================
# 6. METRICS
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
# 7. TRAIN ONE EPOCH
# =====================================================

def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    epoch,
    max_batches=None
):

    model.train()

    total_loss = 0.0
    batches = 0

    start_time = time.time()

    for batch in loader:

        if max_batches is not None and batches >= max_batches:
            break

        graph_nodes = batch.x.size(0)

        print(
            f"\nEpoch {epoch} | "
            f"Batch {batches + 1} | "
            f"Nodes: {graph_nodes}"
        )

        batch = batch.to(DEVICE)

        optimizer.zero_grad(set_to_none=True)

        outputs = model(batch)

        labels = batch.y.view(-1)

        loss = criterion(outputs, labels)

        if not torch.isfinite(loss):
            raise RuntimeError(
                f"Non-finite loss at epoch {epoch}, "
                f"batch {batches + 1}"
            )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        total_loss += loss.item()
        batches += 1

        print(f"Loss: {loss.item():.4f}")

    if batches == 0:
        raise RuntimeError("No training graphs processed.")

    elapsed = time.time() - start_time

    return total_loss / batches, batches, elapsed


# =====================================================
# 8. VALIDATION
# =====================================================

def evaluate(model, loader, criterion, max_batches=None):

    model.eval()

    total_loss = 0.0
    batches = 0

    actual = []
    predicted = []
    probabilities = []

    with torch.inference_mode():

        for batch in loader:

            if max_batches is not None and batches >= max_batches:
                break

            batch = batch.to(DEVICE)

            outputs = model(batch)

            labels = batch.y.view(-1)

            loss = criterion(outputs, labels)

            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite validation loss.")

            total_loss += loss.item()
            batches += 1

            probs = torch.softmax(outputs, dim=1)[:, 1]

            predictions = outputs.argmax(dim=1)

            actual.extend(labels.cpu().tolist())
            predicted.extend(predictions.cpu().tolist())
            probabilities.extend(probs.cpu().tolist())

    if batches == 0:
        raise RuntimeError("No validation graphs processed.")

    metrics = calculate_metrics(
        actual,
        predicted,
        probabilities
    )

    return total_loss / batches, metrics


# =====================================================
# 9. SAFE CHECKPOINT SAVING
# =====================================================

def atomic_save(data, path):

    temporary_path = path.with_name(path.name + ".tmp")

    try:
        torch.save(data, temporary_path)
        os.replace(temporary_path, path)

    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def save_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    epoch,
    best_f1,
    patience_counter
):

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "best_f1": best_f1,
        "patience_counter": patience_counter,
        "seed": SEED,
        "torch_rng_state": torch.get_rng_state()
    }

    if torch.cuda.is_available():
        checkpoint["cuda_rng_state"] = torch.cuda.get_rng_state_all()

    atomic_save(checkpoint, path)


# =====================================================
# 10. RESUME CHECKPOINT
# =====================================================

def load_checkpoint(
    model,
    optimizer,
    scheduler
):

    if not LAST_CHECKPOINT_PATH.exists():

        print("No previous checkpoint found.")
        return 1, -1.0, 0

    print("\nLoading previous training checkpoint...")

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

    if "torch_rng_state" in checkpoint:
        torch.set_rng_state(
            checkpoint["torch_rng_state"].cpu()
        )

    if (
        DEVICE.type == "cuda"
        and "cuda_rng_state" in checkpoint
    ):
        torch.cuda.set_rng_state_all(
            checkpoint["cuda_rng_state"]
        )

    start_epoch = checkpoint["epoch"] + 1

    best_f1 = checkpoint["best_f1"]

    patience_counter = checkpoint.get(
        "patience_counter", 0
    )

    print("Resuming from epoch:", start_epoch)
    print("Previous best F1:", best_f1)

    return start_epoch, best_f1, patience_counter


# =====================================================
# 11. MAIN
# =====================================================

def main():

    print("\n========================================")
    print("       CODESHIELD GNN TRAINING")
    print("========================================")

    print("Device:", DEVICE)
    print("Run mode:", RUN_MODE)
    print("Batch size:", BATCH_SIZE)
    print("CPU threads:", NUM_THREADS)

    if RUN_MODE not in ("smoke", "full"):
        raise ValueError("Invalid RUN_MODE.")

    if RUN_MODE == "smoke":

        train_limit = SMOKE_TRAIN_BATCHES
        valid_limit = SMOKE_VALID_BATCHES
        total_epochs = 1

    else:

        train_limit = None
        valid_limit = None
        total_epochs = EPOCHS

    print("\nLoading datasets...")

    train_loader = create_loader("train")
    valid_loader = create_loader("valid")

    print("\nInitializing GNN model...")

    model = CodeShieldGNN().to(DEVICE)

    criterion = create_criterion()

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
    patience_counter = 0

    # -----------------------------------------
    # RESUME FULL TRAINING
    # -----------------------------------------

    if RUN_MODE == "full" and RESUME:

        (
            start_epoch,
            best_f1,
            patience_counter
        ) = load_checkpoint(
            model,
            optimizer,
            scheduler
        )

    # -----------------------------------------
    # TRAINING LOOP
    # -----------------------------------------

    for epoch in range(start_epoch, total_epochs + 1):

        print("\n----------------------------------------")
        print(f"Epoch {epoch}/{total_epochs}")
        print("----------------------------------------")

        train_loss, batches, elapsed = train_one_epoch(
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

        print("\nTRAINING RESULTS")

        print(f"Training loss   : {train_loss:.4f}")
        print(f"Validation loss : {val_loss:.4f}")
        print(f"Accuracy        : {accuracy:.4f}")
        print(f"Precision       : {precision:.4f}")
        print(f"Recall          : {recall:.4f}")
        print(f"F1 score        : {f1:.4f}")
        print(f"ROC-AUC         : {auc:.4f}")
        print(f"Training batches: {batches}")
        print(f"Time            : {elapsed:.2f} seconds")

        # -------------------------------------
        # SMOKE TEST
        # -------------------------------------

        if RUN_MODE == "smoke":

            atomic_save(
                model.state_dict(),
                SMOKE_MODEL_PATH
            )

            print("\nSmoke-test model saved.")
            continue

        # -------------------------------------
        # SAVE BEST MODEL
        # -------------------------------------

        if f1 > best_f1:

            best_f1 = f1
            patience_counter = 0

            best_model = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "best_f1": best_f1
            }

            atomic_save(
                best_model,
                BEST_MODEL_PATH
            )

            print("Best model saved.")

        else:

            patience_counter += 1

        # -------------------------------------
        # SAVE LAST CHECKPOINT
        # -------------------------------------

        save_checkpoint(
            LAST_CHECKPOINT_PATH,
            model,
            optimizer,
            scheduler,
            epoch,
            best_f1,
            patience_counter
        )

        print("Training checkpoint saved.")

        # -------------------------------------
        # EARLY STOPPING
        # -------------------------------------

        if patience_counter >= PATIENCE:

            print("\nEarly stopping activated.")
            break

    print("\n========================================")
    print("       CODESHIELD TRAINING FINISHED")
    print("========================================")

    if RUN_MODE == "smoke":

        print("Smoke test completed.")
        print("Model:", SMOKE_MODEL_PATH)

    else:

        print("Best validation F1:", best_f1)
        print("Best model:", BEST_MODEL_PATH)


if __name__ == "__main__":
    main()
