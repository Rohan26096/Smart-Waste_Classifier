"""ConvNeXt-Tiny training for Smart Waste Classifier.
Uses the existing data/splits.csv and saves outputs separately from MobileNetV2.
"""
from pathlib import Path
import copy, json, random, time
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import models, transforms
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, classification_report
)
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
SPLIT_FILE = ROOT / "data" / "splits.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
MODEL_PATH = MODEL_DIR / "convnext_tiny_waste.pth"

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
SEED = 42
SIZE = 224
RESIZE_SIZE = 256
BATCH_SIZE = 8
EPOCHS = 25
PATIENCE = 5
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def seed_everything():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


class SplitDataset(Dataset):
    def __init__(self, rows, transform):
        self.rows = rows.reset_index(drop=True)
        self.transform = transform
        self.class_to_idx = {name: i for i, name in enumerate(CLASSES)}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows.iloc[index]
        with Image.open(ROOT / row["path"]) as image:
            image = image.convert("RGB")
        return self.transform(image), self.class_to_idx[row["label"]]


def load_existing_splits():
    if not SPLIT_FILE.exists():
        raise FileNotFoundError("data/splits.csv is missing. No split will be generated.")
    rows = pd.read_csv(SPLIT_FILE)
    required = {"path", "label", "split"}
    if not required.issubset(rows.columns):
        raise ValueError("splits.csv must contain path, label and split columns.")
    if not set(rows["label"]).issubset(set(CLASSES)):
        raise ValueError("Unexpected class in splits.csv.")
    if not set(rows["split"]).issubset({"train", "val", "test"}):
        raise ValueError("Unexpected split name in splits.csv.")
    for path in rows["path"]:
        if not (ROOT / path).is_file():
            raise FileNotFoundError(f"Missing image: {path}")
    for name in ("train", "val", "test"):
        if not (rows["split"] == name).any():
            raise ValueError(f"No samples in {name} split.")
    print("Using existing split. No new split will be generated.")
    print(rows.groupby(["split", "label"]).size().unstack(fill_value=0))
    return rows


train_transform = transforms.Compose([
    transforms.Resize((RESIZE_SIZE, RESIZE_SIZE)),
    transforms.RandomCrop(SIZE),
    transforms.RandomHorizontalFlip(0.5),
    transforms.RandomRotation(10),
    transforms.RandomPerspective(distortion_scale=0.15, p=0.25),
    transforms.ColorJitter(
        brightness=0.18, contrast=0.18, saturation=0.12, hue=0.02
    ),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

eval_transform = transforms.Compose([
    transforms.Resize((RESIZE_SIZE, RESIZE_SIZE)),
    transforms.CenterCrop(SIZE),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def build_model(device):
    model = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT)
    in_features = model.classifier[2].in_features
    model.classifier[2] = nn.Linear(in_features, len(CLASSES))
    return model.to(device)


def evaluate(model, loader, device, criterion=None):
    model.eval()
    y_true, y_pred, losses = [], [], []
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            if criterion is not None:
                losses.append(criterion(logits, labels).item())
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(logits.argmax(1).cpu().tolist())

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(CLASSES))), zero_division=0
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
        "y_pred": y_pred,
    }


def main():
    seed_everything()
    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    rows = load_existing_splits()

    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print("\nTraining device:", device)
    print("Batch size:", BATCH_SIZE)

    train_rows = rows[rows.split == "train"]
    val_rows = rows[rows.split == "val"]
    test_rows = rows[rows.split == "test"]

    train_loader = DataLoader(
        SplitDataset(train_rows, train_transform),
        batch_size=BATCH_SIZE, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        SplitDataset(val_rows, eval_transform),
        batch_size=BATCH_SIZE, shuffle=False, num_workers=0
    )
    test_loader = DataLoader(
        SplitDataset(test_rows, eval_transform),
        batch_size=BATCH_SIZE, shuffle=False, num_workers=0
    )

    print("\nLoading pretrained ConvNeXt-Tiny...")
    model = build_model(device)

    counts = train_rows["label"].value_counts()
    class_weights = torch.tensor(
        [len(train_rows) / (len(CLASSES) * counts[c]) for c in CLASSES],
        dtype=torch.float32, device=device
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.AdamW([
        {"params": model.features.parameters(), "lr": 1e-5},
        {"params": model.classifier.parameters(), "lr": 1e-4},
    ], weight_decay=1e-4)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )

    best_f1, best_state, stale = -1.0, None, 0
    history = []
    print("\nStarting training...\n")

    for epoch in range(EPOCHS):
        model.train()
        train_losses = []
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        train_loss = float(np.mean(train_losses))
        val = evaluate(model, val_loader, device, criterion)
        scheduler.step(val["f1_macro"])
        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val["loss"],
            "val_accuracy": val["accuracy"],
            "val_macro_f1": val["f1_macro"],
        })
        print(
            f"Epoch {epoch+1}/{EPOCHS} | Train loss {train_loss:.4f} | "
            f"Val loss {val['loss']:.4f} | Val accuracy {val['accuracy']:.4f} | "
            f"Val macro-F1 {val['f1_macro']:.4f}"
        )

        if val["f1_macro"] > best_f1:
            best_f1 = val["f1_macro"]
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
            torch.save({
                "model_state_dict": best_state,
                "classes": CLASSES,
                "input_size": SIZE,
                "architecture": "convnext_tiny",
                "confidence_threshold": 0.60,
                "best_validation_macro_f1": best_f1,
            }, MODEL_PATH)
        else:
            stale += 1

        if stale >= PATIENCE:
            print("\nEarly stopping.")
            break

    if best_state is None:
        raise RuntimeError("Training did not produce a checkpoint.")

    print("\nEvaluating best checkpoint on test set...")
    model.load_state_dict(best_state)
    test = evaluate(model, test_loader, device)
    cm = confusion_matrix(
        test["y_true"], test["y_pred"], labels=list(range(len(CLASSES)))
    )
    report = classification_report(
        test["y_true"], test["y_pred"], labels=list(range(len(CLASSES))),
        target_names=CLASSES, output_dict=True, zero_division=0
    )

    # Simple inference timing estimate, including warm-up.
    model.eval()
    sample, _ = next(iter(test_loader))
    sample = sample.to(device)
    with torch.no_grad():
        for _ in range(3):
            model(sample)
        if device.type == "mps":
            torch.mps.synchronize()
        start = time.perf_counter()
        for _ in range(10):
            model(sample)
        if device.type == "mps":
            torch.mps.synchronize()
    batch_ms = (time.perf_counter() - start) * 1000 / 10

    summary = {
        "architecture": "ConvNeXt-Tiny",
        "classes": CLASSES,
        "test_samples": len(test["y_true"]),
        "accuracy": test["accuracy"],
        "precision_macro": test["precision_macro"],
        "recall_macro": test["recall_macro"],
        "f1_macro": test["f1_macro"],
        "precision_per_class": test["precision_per_class"],
        "recall_per_class": test["recall_per_class"],
        "f1_per_class": test["f1_per_class"],
        "best_validation_macro_f1": best_f1,
        "device": str(device),
        "checkpoint_size_mb": round(MODEL_PATH.stat().st_size / (1024 * 1024), 2),
        "approx_average_image_inference_ms": round(batch_ms / len(sample), 2),
    }

    (REPORT_DIR / "convnext_tiny_metrics.json").write_text(
        json.dumps(summary, indent=2)
    )
    (REPORT_DIR / "convnext_tiny_classification_report.json").write_text(
        json.dumps(report, indent=2)
    )
    pd.DataFrame(history).to_csv(
        REPORT_DIR / "convnext_tiny_training_history.csv", index=False
    )
    pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(
        REPORT_DIR / "convnext_tiny_confusion_matrix.csv"
    )

    plt.figure(figsize=(8, 6))
    plt.imshow(cm, cmap="Blues")
    plt.colorbar()
    plt.xticks(range(len(CLASSES)), CLASSES, rotation=35, ha="right")
    plt.yticks(range(len(CLASSES)), CLASSES)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("ConvNeXt-Tiny Confusion Matrix")
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            plt.text(j, i, cm[i, j], ha="center", va="center")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "convnext_tiny_confusion_matrix.png", dpi=160)
    plt.close()

    hist = pd.DataFrame(history)
    plt.figure(figsize=(8, 5))
    plt.plot(hist["epoch"], hist["train_loss"], label="Training loss")
    plt.plot(hist["epoch"], hist["val_loss"], label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("ConvNeXt-Tiny Training History")
    plt.legend()
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "convnext_tiny_loss_curve.png", dpi=160)
    plt.close()

    print("\nCONVNEXT-TINY TEST RESULTS")
    print(json.dumps(summary, indent=2))
    print("\nCheckpoint saved:", MODEL_PATH)
    print("MobileNetV2 checkpoints and reports were not modified.")


if __name__ == "__main__":
    main()
