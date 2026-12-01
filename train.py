"""Train MobileNetV2 using a fixed stratified 70/15/15 split."""
from pathlib import Path
import argparse, copy, json, random, time
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, models, transforms
from torchvision.models import MobileNet_V2_Weights
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "raw"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
SPLIT_FILE = ROOT / "data" / "splits.csv"
CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
SEED = 42
SIZE = 224
BATCH_SIZE = 32

def seed_everything(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

class SplitDataset(Dataset):
    def __init__(self, rows, transform):
        self.rows = rows.reset_index(drop=True)
        self.transform = transform
        self.class_to_idx = {name: i for i, name in enumerate(CLASSES)}
    def __len__(self): return len(self.rows)
    def __getitem__(self, idx):
        row = self.rows.iloc[idx]
        from PIL import Image
        image = Image.open(ROOT / row.path).convert("RGB")
        return self.transform(image), self.class_to_idx[row.label]

def create_splits():
    from sklearn.model_selection import train_test_split
    imagefolder = datasets.ImageFolder(DATA_DIR)
    if sorted(imagefolder.classes) != sorted(CLASSES):
        raise ValueError(f"Expected folders {CLASSES}; found {imagefolder.classes}")
    rows = pd.DataFrame([
        {"path": str(Path(path).relative_to(ROOT)), "label": imagefolder.classes[target]}
        for path, target in imagefolder.samples
    ])
    train_idx, temp_idx = train_test_split(
        np.arange(len(rows)), test_size=0.30, random_state=SEED,
        stratify=rows.label
    )
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.50, random_state=SEED,
        stratify=rows.iloc[temp_idx].label
    )
    rows["split"] = ""
    rows.loc[train_idx, "split"] = "train"
    rows.loc[val_idx, "split"] = "val"
    rows.loc[test_idx, "split"] = "test"
    SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(SPLIT_FILE, index=False)
    print(rows.groupby(["split", "label"]).size().unstack(fill_value=0))
    return rows

def build_model(pretrained=True):
    weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v2(weights=weights)
    model.classifier[1] = nn.Linear(model.last_channel, len(CLASSES))
    return model

def evaluate(model, loader, device, criterion=None):
    model.eval(); y_true, y_pred, losses = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            if criterion: losses.append(criterion(logits, y).item())
            y_true.extend(y.cpu().numpy()); y_pred.extend(logits.argmax(1).cpu().numpy())
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(CLASSES))), zero_division=0
    )
    return {
        "loss": float(np.mean(losses)) if losses else None,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(np.mean(p)),
        "recall_macro": float(np.mean(r)),
        "f1_macro": float(np.mean(f)),
        "precision_per_class": p.tolist(), "recall_per_class": r.tolist(),
        "f1_per_class": f.tolist(), "y_true": y_true, "y_pred": y_pred
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--head-epochs", type=int, default=5)
    parser.add_argument("--patience", type=int, default=5)
    args = parser.parse_args()
    seed_everything()
    if not DATA_DIR.exists(): raise FileNotFoundError("Run: python download_dataset.py")
    rows = create_splits()
    train_tf = transforms.Compose([
        transforms.Resize((SIZE, SIZE)),
        transforms.RandomRotation(12),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10),
        transforms.ToTensor(),
        transforms.Normalize([.485,.456,.406], [.229,.224,.225])
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((SIZE, SIZE)), transforms.ToTensor(),
        transforms.Normalize([.485,.456,.406], [.229,.224,.225])
    ])
    loaders = {}
    for split, tf, shuffle in [("train", train_tf, True), ("val", eval_tf, False), ("test", eval_tf, False)]:
        ds = SplitDataset(rows[rows.split == split], tf)
        loaders[split] = DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle,
                                    num_workers=0, pin_memory=False)
    device = torch.device("mps" if torch.backends.mps.is_available()
                          else "cuda" if torch.cuda.is_available() else "cpu")
    print("Training device:", device)
    model = build_model(pretrained=True).to(device)
    for param in model.features.parameters(): param.requires_grad = False
    class_counts = rows[rows.split == "train"].label.value_counts()
    weights = torch.tensor([len(rows[rows.split == "train"]) / (len(CLASSES) * class_counts[c])
                            for c in CLASSES], dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.classifier.parameters(), lr=1e-3)
    history, best_f1, best_state, stale = [], -1, None, 0
    MODEL_DIR.mkdir(exist_ok=True); REPORT_DIR.mkdir(exist_ok=True)

    total_epochs = args.epochs
    for epoch in range(total_epochs):
        if epoch == args.head_epochs:
            for param in model.features.parameters(): param.requires_grad = True
            optimizer = torch.optim.Adam([
                {"params": model.features.parameters(), "lr": 1e-5},
                {"params": model.classifier.parameters(), "lr": 1e-4}
            ])
        model.train()
        running = []
        for x, y in loaders["train"]:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward(); optimizer.step()
            running.append(loss.item())
        val = evaluate(model, loaders["val"], device, criterion)
        row = {"epoch": epoch + 1, "train_loss": float(np.mean(running)),
               "val_loss": val["loss"], "val_accuracy": val["accuracy"],
               "val_macro_f1": val["f1_macro"]}
        history.append(row)
        print(f"Epoch {epoch+1}/{total_epochs} | train loss {row['train_loss']:.4f} "
              f"| val loss {row['val_loss']:.4f} | val macro-F1 {row['val_macro_f1']:.4f}")
        if val["f1_macro"] > best_f1:
            best_f1, stale = val["f1_macro"], 0
            best_state = copy.deepcopy(model.state_dict())
            torch.save({"model_state_dict": best_state, "classes": CLASSES,
                        "input_size": SIZE, "confidence_threshold": 0.60},
                       MODEL_DIR / "mobilenetv2_waste.pth")
        else:
            stale += 1
        if stale >= args.patience:
            print("Early stopping."); break

    model.load_state_dict(best_state)
    test = evaluate(model, loaders["test"], device)
    cm = confusion_matrix(test["y_true"], test["y_pred"], labels=list(range(len(CLASSES))))
    report = classification_report(test["y_true"], test["y_pred"], labels=list(range(len(CLASSES))),
                                    target_names=CLASSES, output_dict=True, zero_division=0)
    summary = {k: v for k, v in test.items() if k not in ("y_true", "y_pred")}
    summary.update({"classes": CLASSES, "test_samples": len(test["y_true"]),
                    "best_validation_macro_f1": best_f1, "device": str(device)})
    (REPORT_DIR / "metrics.json").write_text(json.dumps(summary, indent=2))
    (REPORT_DIR / "classification_report.json").write_text(json.dumps(report, indent=2))
    pd.DataFrame(history).to_csv(REPORT_DIR / "training_history.csv", index=False)
    pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(REPORT_DIR / "confusion_matrix.csv")
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, cmap="Blues"); plt.colorbar()
    plt.xticks(range(6), CLASSES, rotation=35, ha="right")
    plt.yticks(range(6), CLASSES); plt.xlabel("Predicted"); plt.ylabel("Actual")
    plt.title("MobileNetV2 Test Confusion Matrix")
    for i in range(6):
        for j in range(6): plt.text(j, i, cm[i,j], ha="center", va="center")
    plt.tight_layout(); plt.savefig(REPORT_DIR / "confusion_matrix.png", dpi=160); plt.close()
    hist = pd.DataFrame(history)
    plt.figure(figsize=(8,5)); plt.plot(hist.epoch, hist.train_loss, label="Train")
    plt.plot(hist.epoch, hist.val_loss, label="Validation")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("Training and Validation Loss")
    plt.legend(); plt.tight_layout(); plt.savefig(REPORT_DIR / "loss_curve.png", dpi=160); plt.close()
    print("\nTest metrics:")
    print(json.dumps(summary, indent=2))
    print("Saved model and reports.")

if __name__ == "__main__": main()
