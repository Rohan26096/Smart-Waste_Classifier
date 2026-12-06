"""
Optimized ConvNeXt-Tiny training for Smart Waste Classifier.

- Reuses data/splits.csv exactly; never creates or changes a split.
- Prefers NVIDIA CUDA over MPS/CPU.
- Uses CUDA mixed precision and channels-last memory format when available.
- Saves a separate checkpoint and report set; does not overwrite MobileNetV2
  or the original ConvNeXt outputs.
"""

from __future__ import annotations

import copy
import json
import os
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFile
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parent
SPLIT_FILE = ROOT / "data" / "splits.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
MODEL_PATH = MODEL_DIR / "convnext_tiny_optimized.pth"

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
CLASS_TO_IDX = {name: index for index, name in enumerate(CLASSES)}

SEED = 42
IMAGE_SIZE = 224
RESIZE_SIZE = 256
BATCH_SIZE = int(os.getenv("CONVNEXT_BATCH_SIZE", "8"))
EPOCHS = int(os.getenv("CONVNEXT_EPOCHS", "18"))
PATIENCE = int(os.getenv("CONVNEXT_PATIENCE", "5"))
NUM_WORKERS = int(os.getenv("CONVNEXT_WORKERS", "2"))
BACKBONE_LR = 1.0e-5
HEAD_LR = 1.0e-4
WEIGHT_DECAY = 1.0e-4
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
ImageFile.LOAD_TRUNCATED_IMAGES = False


def seed_everything() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        # Benchmarking is faster for the fixed 224x224 input dimensions.
        torch.backends.cudnn.benchmark = True
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")


class SplitDataset(Dataset):
    def __init__(self, rows: pd.DataFrame, transform):
        self.rows = rows.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows.iloc[index]
        image_path = ROOT / str(row["path"])
        try:
            with Image.open(image_path) as image:
                image = image.convert("RGB")
                tensor = self.transform(image)
        except Exception as exc:
            raise RuntimeError(f"Could not load image {image_path}: {exc}") from exc
        return tensor, CLASS_TO_IDX[str(row["label"])]


def load_existing_splits() -> pd.DataFrame:
    if not SPLIT_FILE.is_file():
        raise FileNotFoundError(
            f"{SPLIT_FILE} is missing. This script will not generate a new split."
        )

    rows = pd.read_csv(SPLIT_FILE)
    required = {"path", "label", "split"}
    if not required.issubset(rows.columns):
        raise ValueError(f"splits.csv must contain columns: {sorted(required)}")

    rows = rows.copy()
    for column in ("path", "label", "split"):
        rows[column] = rows[column].astype(str).str.strip()

    if rows[list(required)].isna().any().any():
        raise ValueError("splits.csv contains missing required values.")
    if rows["path"].duplicated().any():
        duplicates = rows.loc[rows["path"].duplicated(), "path"].head(10).tolist()
        raise ValueError(f"Duplicate image paths in splits.csv: {duplicates}")
    if not set(rows["label"]).issubset(CLASS_TO_IDX):
        raise ValueError(f"Unexpected labels: {sorted(set(rows['label']) - set(CLASSES))}")
    if not set(rows["split"]).issubset({"train", "val", "test"}):
        raise ValueError(f"Unexpected split names: {sorted(set(rows['split']))}")

    for split_name in ("train", "val", "test"):
        subset = rows[rows["split"] == split_name]
        if subset.empty:
            raise ValueError(f"No samples in '{split_name}' split.")
        missing_classes = sorted(set(CLASSES) - set(subset["label"]))
        if missing_classes:
            raise ValueError(f"{split_name} split is missing classes: {missing_classes}")

    missing_paths = [p for p in rows["path"] if not (ROOT / p).is_file()]
    if missing_paths:
        raise FileNotFoundError(
            f"{len(missing_paths)} split image(s) are missing. Examples: {missing_paths[:10]}"
        )

    # Ensure labels agree with the parent class folder.
    mismatches = rows[
        rows.apply(lambda r: Path(r["path"]).parent.name != r["label"], axis=1)
    ]
    if not mismatches.empty:
        raise ValueError(
            "Some CSV labels do not match their image parent folder. "
            f"Examples: {mismatches[['path', 'label']].head(5).to_dict('records')}"
        )

    print("\nUsing the existing data/splits.csv. No split was generated or modified.")
    print("\nSplit counts:")
    print(rows.groupby(["split", "label"]).size().unstack(fill_value=0))
    print("\nTotal images:", len(rows))
    return rows


def choose_device() -> torch.device:
    # This project is running on Windows/NVIDIA hardware: CUDA must take priority.
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_transforms():
    train_transform = transforms.Compose([
        transforms.Resize((RESIZE_SIZE, RESIZE_SIZE)),
        transforms.RandomCrop(IMAGE_SIZE),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(
            brightness=0.15, contrast=0.15, saturation=0.10, hue=0.02
        ),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((RESIZE_SIZE, RESIZE_SIZE)),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    return train_transform, eval_transform


def build_model(device: torch.device):
    print("Loading pretrained ConvNeXt-Tiny weights...")
    weights = models.ConvNeXt_Tiny_Weights.DEFAULT
    model = models.convnext_tiny(weights=weights)
    in_features = model.classifier[2].in_features
    model.classifier[2] = nn.Linear(in_features, len(CLASSES))
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    return model.to(device)


def make_grad_scaler(enabled: bool):
    # Supports both current and older PyTorch AMP APIs.
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def autocast_context(device: torch.device, enabled: bool):
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16, enabled=enabled)
    return torch.autocast(device_type="cpu", enabled=False)


def evaluate(model, loader, device, criterion, use_amp, channels_last):
    model.eval()
    y_true, y_pred = [], []
    loss_sum = 0.0
    sample_count = 0

    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device, non_blocking=(device.type == "cuda"))
            labels = labels.to(device, non_blocking=(device.type == "cuda"))
            if channels_last:
                images = images.contiguous(memory_format=torch.channels_last)

            with autocast_context(device, use_amp):
                logits = model(images)
                loss = criterion(logits, labels)

            batch_size = labels.size(0)
            loss_sum += float(loss.item()) * batch_size
            sample_count += batch_size
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(logits.argmax(dim=1).cpu().tolist())

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(range(len(CLASSES))),
        zero_division=0,
    )
    return {
        "loss": loss_sum / max(sample_count, 1),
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


def save_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main():
    seed_everything()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    if BATCH_SIZE < 1 or EPOCHS < 1 or PATIENCE < 1:
        raise ValueError("Batch size, epochs and patience must all be positive.")

    rows = load_existing_splits()
    device = choose_device()
    use_amp = device.type == "cuda"
    channels_last = device.type == "cuda"

    print(f"\nPyTorch: {torch.__version__}")
    print(f"Training device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA: {torch.version.cuda}")
        print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GiB")
    print(f"AMP: {'enabled (FP16)' if use_amp else 'disabled'}")
    print(f"Batch size: {BATCH_SIZE} | Epoch limit: {EPOCHS} | Early-stop patience: {PATIENCE}")
    print(f"DataLoader workers: {NUM_WORKERS}")

    train_rows = rows[rows["split"] == "train"]
    val_rows = rows[rows["split"] == "val"]
    test_rows = rows[rows["split"] == "test"]

    train_transform, eval_transform = build_transforms()
    loader_kwargs = {
        "num_workers": NUM_WORKERS,
        "pin_memory": device.type == "cuda",
    }
    if NUM_WORKERS > 0:
        loader_kwargs["persistent_workers"] = True

    train_loader = DataLoader(
        SplitDataset(train_rows, train_transform),
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=False,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        SplitDataset(val_rows, eval_transform),
        batch_size=BATCH_SIZE,
        shuffle=False,
        **loader_kwargs,
    )
    test_loader = DataLoader(
        SplitDataset(test_rows, eval_transform),
        batch_size=BATCH_SIZE,
        shuffle=False,
        **loader_kwargs,
    )

    model = build_model(device)
    if channels_last:
        model = model.to(memory_format=torch.channels_last)

    counts = train_rows["label"].value_counts()
    class_weights = torch.tensor(
        [len(train_rows) / (len(CLASSES) * counts[name]) for name in CLASSES],
        dtype=torch.float32,
        device=device,
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.AdamW(
        [
            {"params": model.features.parameters(), "lr": BACKBONE_LR},
            {"params": model.classifier.parameters(), "lr": HEAD_LR},
        ],
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )
    scaler = make_grad_scaler(use_amp)

    best_f1 = -1.0
    best_state = None
    stale_epochs = 0
    history = []
    start_training = time.perf_counter()

    print("\nStarting ConvNeXt-Tiny fine-tuning...\n")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss_sum = 0.0
        train_samples = 0
        epoch_start = time.perf_counter()

        for images, labels in train_loader:
            images = images.to(device, non_blocking=(device.type == "cuda"))
            labels = labels.to(device, non_blocking=(device.type == "cuda"))
            if channels_last:
                images = images.contiguous(memory_format=torch.channels_last)

            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device, use_amp):
                logits = model(images)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            batch_n = labels.size(0)
            train_loss_sum += float(loss.detach().item()) * batch_n
            train_samples += batch_n

        train_loss = train_loss_sum / max(train_samples, 1)
        val = evaluate(model, val_loader, device, criterion, use_amp, channels_last)
        scheduler.step(val["f1_macro"])

        current_backbone_lr = optimizer.param_groups[0]["lr"]
        current_head_lr = optimizer.param_groups[1]["lr"]
        elapsed = time.perf_counter() - epoch_start
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val["loss"],
            "val_accuracy": val["accuracy"],
            "val_macro_f1": val["f1_macro"],
            "backbone_lr": current_backbone_lr,
            "head_lr": current_head_lr,
            "epoch_seconds": elapsed,
        })

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"train loss {train_loss:.4f} | val loss {val['loss']:.4f} | "
            f"val acc {val['accuracy']:.4f} | val macro-F1 {val['f1_macro']:.4f} | "
            f"{elapsed:.1f}s"
        )

        if val["f1_macro"] > best_f1:
            best_f1 = val["f1_macro"]
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
            checkpoint = {
                "model_state_dict": best_state,
                "classes": CLASSES,
                "input_size": IMAGE_SIZE,
                "architecture": "convnext_tiny",
                "confidence_threshold": 0.60,
                "best_validation_macro_f1": best_f1,
                "seed": SEED,
                "normalization_mean": MEAN,
                "normalization_std": STD,
            }
            temporary_path = MODEL_PATH.with_suffix(".tmp")
            torch.save(checkpoint, temporary_path)
            temporary_path.replace(MODEL_PATH)
            print(f"  -> New best checkpoint saved (validation macro-F1 {best_f1:.4f})")
        else:
            stale_epochs += 1

        if stale_epochs >= PATIENCE:
            print(f"\nEarly stopping after {epoch} epochs.")
            break

    if best_state is None:
        raise RuntimeError("Training ended without producing a best checkpoint.")

    training_seconds = time.perf_counter() - start_training
    model.load_state_dict(best_state)

    print("\nEvaluating the best checkpoint on the untouched test split...")
    test = evaluate(model, test_loader, device, criterion, use_amp, channels_last)
    cm = confusion_matrix(
        test["y_true"], test["y_pred"], labels=list(range(len(CLASSES)))
    )
    report = classification_report(
        test["y_true"],
        test["y_pred"],
        labels=list(range(len(CLASSES))),
        target_names=CLASSES,
        output_dict=True,
        zero_division=0,
    )

    # Measure batch inference after warm-up; synchronize CUDA for valid timing.
    model.eval()
    sample_images, _ = next(iter(test_loader))
    sample_images = sample_images.to(device)
    if channels_last:
        sample_images = sample_images.contiguous(memory_format=torch.channels_last)
    with torch.inference_mode():
        with autocast_context(device, use_amp):
            for _ in range(3):
                model(sample_images)
            if device.type == "cuda":
                torch.cuda.synchronize()
            elif device.type == "mps":
                torch.mps.synchronize()
            timing_start = time.perf_counter()
            repeats = 10
            for _ in range(repeats):
                model(sample_images)
            if device.type == "cuda":
                torch.cuda.synchronize()
            elif device.type == "mps":
                torch.mps.synchronize()
    average_batch_ms = (time.perf_counter() - timing_start) * 1000 / repeats
    average_image_ms = average_batch_ms / len(sample_images)

    summary = {
        "architecture": "ConvNeXt-Tiny",
        "classes": CLASSES,
        "test_samples": len(test["y_true"]),
        "loss": test["loss"],
        "accuracy": test["accuracy"],
        "precision_macro": test["precision_macro"],
        "recall_macro": test["recall_macro"],
        "f1_macro": test["f1_macro"],
        "precision_per_class": test["precision_per_class"],
        "recall_per_class": test["recall_per_class"],
        "f1_per_class": test["f1_per_class"],
        "best_validation_macro_f1": best_f1,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "pytorch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "mixed_precision": use_amp,
        "batch_size": BATCH_SIZE,
        "epochs_completed": len(history),
        "training_seconds": round(training_seconds, 2),
        "checkpoint_size_mb": round(MODEL_PATH.stat().st_size / (1024 * 1024), 2),
        "approx_average_image_inference_ms": round(average_image_ms, 2),
        "split_counts": rows["split"].value_counts().to_dict(),
        "seed": SEED,
    }

    save_json(REPORT_DIR / "convnext_tiny_optimized_metrics.json", summary)
    save_json(REPORT_DIR / "convnext_tiny_optimized_classification_report.json", report)
    pd.DataFrame(history).to_csv(
        REPORT_DIR / "convnext_tiny_optimized_training_history.csv", index=False
    )
    pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(
        REPORT_DIR / "convnext_tiny_optimized_confusion_matrix.csv"
    )

    plt.figure(figsize=(8, 6))
    plt.imshow(cm, cmap="Blues")
    plt.colorbar()
    plt.xticks(range(len(CLASSES)), CLASSES, rotation=35, ha="right")
    plt.yticks(range(len(CLASSES)), CLASSES)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("ConvNeXt-Tiny Optimized — Test Confusion Matrix")
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            plt.text(j, i, cm[i, j], ha="center", va="center")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "convnext_tiny_optimized_confusion_matrix.png", dpi=160)
    plt.close()

    hist = pd.DataFrame(history)
    plt.figure(figsize=(8, 5))
    plt.plot(hist["epoch"], hist["train_loss"], label="Training loss")
    plt.plot(hist["epoch"], hist["val_loss"], label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("ConvNeXt-Tiny Optimized — Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "convnext_tiny_optimized_loss_curve.png", dpi=160)
    plt.close()

    print("\nCONVNEXT-TINY TEST RESULTS")
    print(json.dumps(summary, indent=2))
    print(f"\nCheckpoint: {MODEL_PATH}")
    print(f"Reports: {REPORT_DIR}")
    print("\nExisting MobileNetV2 and original ConvNeXt files were not modified.")


if __name__ == "__main__":
    main()
