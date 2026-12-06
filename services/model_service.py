"""Model loading and inference service for Smart Waste Classifier.

Supports ConvNeXt-Tiny (primary) and MobileNetV2 (fallback). The active
model is selected through the ``WASTE_MODEL`` environment variable
(``convnext`` or ``mobilenetv2``). ConvNeXt is the default when its
checkpoint is available.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch
from PIL import Image
from torchvision import models, transforms

BASE = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE / "models"

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
THRESHOLD = 0.60
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

CONVNEXT_CHECKPOINT = MODELS_DIR / "convnext_tiny_optimized.pth"
MOBILENET_CHECKPOINT = MODELS_DIR / "mobilenetv2_waste.pth"

MODEL_ALIASES = {
    "convnext": "convnext",
    "convnext_tiny": "convnext",
    "convnext-tiny": "convnext",
    "mobilenet": "mobilenetv2",
    "mobilenetv2": "mobilenetv2",
    "mobilenet_v2": "mobilenetv2",
    "mobilenet-v2": "mobilenetv2",
}

DISPLAY_NAMES = {
    "convnext": "ConvNeXt-Tiny",
    "mobilenetv2": "MobileNetV2",
}

_CHECKPOINT_PATHS = {
    "convnext": CONVNEXT_CHECKPOINT,
    "mobilenetv2": MOBILENET_CHECKPOINT,
}

# Per-process cache: model name -> bundle dict or None (missing/failed).
_CACHE: dict[str, dict | None] = {}


def normalize_model_name(name: str | None) -> str:
    if not name:
        return "convnext"
    key = str(name).strip().lower()
    return MODEL_ALIASES.get(key, key)


def _resolve_device() -> torch.device:
    pref = os.getenv("WASTE_DEVICE", "auto").strip().lower()
    if pref == "cpu":
        return torch.device("cpu")
    if pref == "cuda":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if pref == "mps":
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    # auto
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _build_convnext() -> torch.nn.Module:
    net = models.convnext_tiny(weights=None)
    in_features = net.classifier[2].in_features
    net.classifier[2] = torch.nn.Linear(in_features, len(CLASSES))
    return net


def _build_mobilenet() -> torch.nn.Module:
    net = models.mobilenet_v2(weights=None)
    net.classifier[1] = torch.nn.Linear(net.last_channel, len(CLASSES))
    return net


_BUILDERS = {
    "convnext": _build_convnext,
    "mobilenetv2": _build_mobilenet,
}


def _eval_transform(name: str) -> transforms.Compose:
    if name == "convnext":
        return transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ])
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def active_model_name() -> str:
    return normalize_model_name(os.getenv("WASTE_MODEL", "convnext"))


def checkpoint_path(name: str) -> Path:
    name = normalize_model_name(name)
    return _CHECKPOINT_PATHS.get(name, _CHECKPOINT_PATHS["convnext"])


def load_model(name: str | None = None) -> dict | None:
    """Load (and cache) a model bundle. Returns None if checkpoint missing."""
    name = normalize_model_name(name if name is not None else active_model_name())
    if name in _CACHE:
        return _CACHE[name]

    path = checkpoint_path(name)
    if not path.exists():
        _CACHE[name] = None
        return None

    device = _resolve_device()
    builder = _BUILDERS.get(name)
    if builder is None:
        _CACHE[name] = None
        return None

    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:
        _CACHE[name] = None
        return None

    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        _CACHE[name] = None
        return None

    ckpt_classes = checkpoint.get("classes")
    if ckpt_classes is not None and list(ckpt_classes) != CLASSES:
        _CACHE[name] = None
        return None

    try:
        net = builder()
        net.load_state_dict(checkpoint["model_state_dict"])
    except Exception:
        _CACHE[name] = None
        return None

    net = net.to(device).eval()

    bundle = {
        "name": name,
        "display_name": DISPLAY_NAMES.get(name, name),
        "architecture": checkpoint.get("architecture", name),
        "model": net,
        "device": device,
        "classes": list(ckpt_classes) if ckpt_classes is not None else list(CLASSES),
        "threshold": float(checkpoint.get("confidence_threshold", THRESHOLD)),
        "transform": _eval_transform(name),
        "checkpoint_path": path,
        "checkpoint_size_mb": round(path.stat().st_size / (1024 * 1024), 2),
    }
    _CACHE[name] = bundle
    return bundle


def get_active_model() -> dict | None:
    return load_model(active_model_name())


def available_models() -> list[str]:
    return ["convnext", "mobilenetv2"]


def clear_cache(name: str | None = None) -> None:
    if name is None:
        _CACHE.clear()
    else:
        _CACHE.pop(normalize_model_name(name), None)


def predict_image(bundle: dict, img: Image.Image) -> dict:
    """Run inference on a PIL image using the given bundle."""
    model = bundle["model"]
    device = bundle["device"]
    prep = bundle["transform"]
    classes = bundle["classes"]
    threshold = bundle["threshold"]

    with torch.inference_mode():
        tensor = prep(img.convert("RGB")).unsqueeze(0).to(device)
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]

    conf, idx = probs.max(0)
    category = classes[int(idx)]

    scores = sorted(
        [
            {
                "class": cls.title(),
                "probability": round(float(prob) * 100, 2),
            }
            for cls, prob in zip(classes, probs.cpu())
        ],
        key=lambda item: item["probability"],
        reverse=True,
    )

    return {
        "raw_class": category,
        "confidence": round(float(conf) * 100, 2),
        "is_confident": float(conf) >= threshold,
        "scores": scores,
        "model": bundle["name"],
        "model_display": bundle["display_name"],
    }
