
"""Fine-tune the existing MobileNetV2 model using the original fixed data split."""

from pathlib import Path
import copy
import json
import random

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image

from torchvision import models, transforms
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report
)
import matplotlib.pyplot as plt


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data" / "raw"
SPLIT_FILE = ROOT / "data" / "splits.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

BASELINE_MODEL = MODEL_DIR / "mobilenetv2_waste_baseline.pth"
IMPROVED_MODEL = MODEL_DIR / "mobilenetv2_waste_improved.pth"

CLASSES = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash"
]

SEED = 42
SIZE = 224
BATCH_SIZE = 32
EPOCHS = 20
PATIENCE = 5

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


# --------------------------------------------------
# REPRODUCIBILITY
# --------------------------------------------------

def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --------------------------------------------------
# DATASET
# --------------------------------------------------

class SplitDataset(Dataset):

    def __init__(self, rows, transform):
        self.rows = rows.reset_index(drop=True)
        self.transform = transform

        self.class_to_idx = {
            name: index
            for index, name in enumerate(CLASSES)
        }

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):

        row = self.rows.iloc[index]

        image_path = ROOT / row["path"]

        with Image.open(image_path) as image:
            image = image.convert("RGB")

        image = self.transform(image)

        label = self.class_to_idx[row["label"]]

        return image, label


# --------------------------------------------------
# LOAD ORIGINAL FIXED SPLIT
# --------------------------------------------------

def load_existing_splits():

    if not SPLIT_FILE.exists():
        raise FileNotFoundError(
            "data/splits.csv is missing."
        )

    rows = pd.read_csv(SPLIT_FILE)

    required_columns = {"path", "label", "split"}

    if not required_columns.issubset(rows.columns):
        raise ValueError(
            "splits.csv must contain path, label and split columns."
        )

    if not set(rows["label"]).issubset(set(CLASSES)):
        raise ValueError("Unexpected class found in splits.csv.")

    if not set(rows["split"]).issubset({"train", "val", "test"}):
        raise ValueError("Unexpected split name found.")

    for path in rows["path"]:
        if not (ROOT / path).is_file():
            raise FileNotFoundError(f"Missing image: {path}")

    print("\nUsing existing split. No new split will be generated.")

    print(
        rows.groupby(["split", "label"])
        .size()
        .unstack(fill_value=0)
    )

    return rows


# --------------------------------------------------
# IMAGE TRANSFORMS
# --------------------------------------------------

train_transform = transforms.Compose([

    transforms.Resize((256, 256)),

    transforms.RandomCrop(SIZE),

    transforms.RandomHorizontalFlip(p=0.5),

    transforms.RandomRotation(degrees=10),

    transforms.RandomPerspective(
        distortion_scale=0.15,
        p=0.25
    ),

    transforms.ColorJitter(
        brightness=0.18,
        contrast=0.18,
        saturation=0.12,
        hue=0.02
    ),

    transforms.ToTensor(),

    transforms.Normalize(MEAN, STD)

])


eval_transform = transforms.Compose([

    transforms.Resize((SIZE, SIZE)),

    transforms.ToTensor(),

    transforms.Normalize(MEAN, STD)

])


# --------------------------------------------------
# MODEL
# --------------------------------------------------

def build_model(device):

    model = models.mobilenet_v2(weights=None)

    model.classifier[1] = nn.Linear(
        model.last_channel,
        len(CLASSES)
    )

    checkpoint = torch.load(
        BASELINE_MODEL,
        map_location=device,
        weights_only=False
    )

    if checkpoint.get("classes") != CLASSES:
        raise ValueError(
            "Checkpoint class order does not match CLASSES."
        )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(device)

    print("\nLoaded original baseline checkpoint.")

    return model


# --------------------------------------------------
# EVALUATION
# --------------------------------------------------

def evaluate(model, loader, device, criterion=None):

    model.eval()

    y_true = []
    y_pred = []
    losses = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)

            if criterion is not None:
                losses.append(
                    criterion(logits, labels).item()
                )

            predictions = logits.argmax(dim=1)

            y_true.extend(labels.cpu().tolist())
            y_pred.extend(predictions.cpu().tolist())

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(range(len(CLASSES))),
        zero_division=0
    )

    return {
        "loss": float(np.mean(losses)) if losses else None,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(np.mean(precision)),
        "recall_macro": float(np.mean(recall)),
        "f1_macro": float(np.mean(f1)),
        "precision_per_class": precision.tolist(),
        "recall_per_class": recall.tolist(),
        "f1_per_class": f1.tolist(),
        "y_true": y_true,
        "y_pred": y_pred
    }


# --------------------------------------------------
# TRAINING
# --------------------------------------------------

def main():

    seed_everything()

    if not BASELINE_MODEL.exists():
        raise FileNotFoundError(
            "Baseline checkpoint not found: "
            "models/mobilenetv2_waste_baseline.pth"
        )

    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)

    rows = load_existing_splits()

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("\nTraining device:", device)

    train_rows = rows[rows["split"] == "train"]
    val_rows = rows[rows["split"] == "val"]
    test_rows = rows[rows["split"] == "test"]

    train_dataset = SplitDataset(
        train_rows,
        train_transform
    )

    val_dataset = SplitDataset(
        val_rows,
        eval_transform
    )

    test_dataset = SplitDataset(
        test_rows,
        eval_transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    model = build_model(device)

    # Fine-tune the existing model with conservative learning rates.

    optimizer = torch.optim.AdamW(
        [
            {
                "params": model.features.parameters(),
                "lr": 1e-5
            },
            {
                "params": model.classifier.parameters(),
                "lr": 5e-5
            }
        ],
        weight_decay=1e-4
    )

    # Preserve the original class-weighting approach.

    class_counts = train_rows["label"].value_counts()

    class_weights = torch.tensor(
        [
            len(train_rows) /
            (len(CLASSES) * class_counts[c])
            for c in CLASSES
        ],
        dtype=torch.float32,
        device=device
    )

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2
    )

    best_f1 = -1
    best_state = None
    stale_epochs = 0
    history = []

    print("\nStarting fine-tuning...\n")

    for epoch in range(EPOCHS):

        model.train()

        running_losses = []

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            logits = model(images)

            loss = criterion(logits, labels)

            loss.backward()

            optimizer.step()

            running_losses.append(loss.item())

        val = evaluate(
            model,
            val_loader,
            device,
            criterion
        )

        train_loss = float(np.mean(running_losses))

        scheduler.step(val["f1_macro"])

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val["loss"],
            "val_accuracy": val["accuracy"],
            "val_macro_f1": val["f1_macro"]
        })

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Train loss: {train_loss:.4f} | "
            f"Val loss: {val['loss']:.4f} | "
            f"Val accuracy: {val['accuracy']:.4f} | "
            f"Val macro-F1: {val['f1_macro']:.4f}"
        )

        if val["f1_macro"] > best_f1:

            best_f1 = val["f1_macro"]
            best_state = copy.deepcopy(model.state_dict())

            stale_epochs = 0

            torch.save(
                {
                    "model_state_dict": best_state,
                    "classes": CLASSES,
                    "input_size": SIZE,
                    "confidence_threshold": 0.60,
                    "best_validation_macro_f1": best_f1
                },
                IMPROVED_MODEL
            )

        else:

            stale_epochs += 1

        if stale_epochs >= PATIENCE:

            print("\nEarly stopping.")

            break

    if best_state is None:
        raise RuntimeError("Training did not produce a valid checkpoint.")

    # --------------------------------------------------
    # FINAL TEST EVALUATION
    # --------------------------------------------------

    print("\nLoading best validation checkpoint...")

    model.load_state_dict(best_state)

    test = evaluate(
        model,
        test_loader,
        device
    )

    cm = confusion_matrix(
        test["y_true"],
        test["y_pred"],
        labels=list(range(len(CLASSES)))
    )

    report = classification_report(
        test["y_true"],
        test["y_pred"],
        labels=list(range(len(CLASSES))),
        target_names=CLASSES,
        output_dict=True,
        zero_division=0
    )

    summary = {
        key: value
        for key, value in test.items()
        if key not in ("y_true", "y_pred")
    }

    summary.update({
        "classes": CLASSES,
        "test_samples": len(test["y_true"]),
        "best_validation_macro_f1": best_f1,
        "device": str(device)
    })

    # Save separate reports. Original reports remain untouched.

    (REPORT_DIR / "improved_metrics.json").write_text(
        json.dumps(summary, indent=2)
    )

    (REPORT_DIR / "improved_classification_report.json").write_text(
        json.dumps(report, indent=2)
    )

    pd.DataFrame(history).to_csv(
        REPORT_DIR / "improved_training_history.csv",
        index=False
    )

    pd.DataFrame(
        cm,
        index=CLASSES,
        columns=CLASSES
    ).to_csv(
        REPORT_DIR / "improved_confusion_matrix.csv"
    )

    # Confusion matrix plot.

    plt.figure(figsize=(8, 6))

    plt.imshow(cm, cmap="Blues")
    plt.colorbar()

    plt.xticks(
        range(len(CLASSES)),
        CLASSES,
        rotation=35,
        ha="right"
    )

    plt.yticks(range(len(CLASSES)), CLASSES)

    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    plt.title("Improved MobileNetV2 Confusion Matrix")

    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            plt.text(
                j,
                i,
                cm[i, j],
                ha="center",
                va="center"
            )

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "improved_confusion_matrix.png",
        dpi=160
    )

    plt.close()

    # Loss curve.

    hist = pd.DataFrame(history)

    plt.figure(figsize=(8, 5))

    plt.plot(
        hist["epoch"],
        hist["train_loss"],
        label="Training loss"
    )

    plt.plot(
        hist["epoch"],
        hist["val_loss"],
        label="Validation loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")

    plt.title("Improved MobileNetV2 Training History")

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "improved_loss_curve.png",
        dpi=160
    )

    plt.close()

    print("\nIMPROVED MODEL TEST RESULTS")
    print(json.dumps(summary, indent=2))

    print("\nSaved improved checkpoint:")
    print(IMPROVED_MODEL)

    print("\nOriginal baseline checkpoint and reports were not modified.")


if __name__ == "__main__":
    main()

