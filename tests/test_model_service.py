import os
import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("WASTE_DEVICE", "cpu")


def _fresh_env(model=None, device="cpu"):
    if model is not None:
        os.environ["WASTE_MODEL"] = model
    os.environ["WASTE_DEVICE"] = device
    import services.model_service as ms
    ms.clear_cache()
    return ms


def test_convnext_checkpoint_loads():
    ms = _fresh_env("convnext", "cpu")
    bundle = ms.load_model("convnext")
    assert bundle is not None
    assert bundle["display_name"] == "ConvNeXt-Tiny"
    assert bundle["classes"] == ["cardboard", "glass", "metal", "paper", "plastic", "trash"]


def test_classes_order():
    ms = _fresh_env("convnext", "cpu")
    bundle = ms.load_model("convnext")
    assert bundle["classes"] == ["cardboard", "glass", "metal", "paper", "plastic", "trash"]


def test_inference_valid_image():
    ms = _fresh_env("convnext", "cpu")
    bundle = ms.load_model("convnext")
    img = Image.open(ROOT / "data/raw/cardboard/cardboard1.jpg")
    result = ms.predict_image(bundle, img)
    assert result["raw_class"] in ms.CLASSES
    assert 0 <= result["confidence"] <= 100
    assert len(result["scores"]) == 6
    assert result["model"] == "convnext"


def test_missing_checkpoint_behavior(tmp_path, monkeypatch):
    ms = _fresh_env("convnext", "cpu")
    monkeypatch.setattr(ms, "checkpoint_path", lambda name: tmp_path / "nope.pth")
    ms.clear_cache()
    bundle = ms.load_model("convnext")
    assert bundle is None


def test_cpu_inference_works():
    ms = _fresh_env("convnext", "cpu")
    bundle = ms.load_model("convnext")
    assert str(bundle["device"]) == "cpu"
    img = Image.open(ROOT / "data/raw/glass/glass1.jpg")
    result = ms.predict_image(bundle, img)
    assert result["raw_class"] in ms.CLASSES


def test_model_selection_switches():
    ms_cn = _fresh_env("convnext", "cpu")
    b1 = ms_cn.load_model("convnext")
    assert b1 is not None and b1["name"] == "convnext"

    ms_mb = _fresh_env("mobilenetv2", "cpu")
    b2 = ms_mb.load_model("mobilenetv2")
    assert b2 is not None and b2["name"] == "mobilenetv2"

    assert ms_mb.load_model("convnext") is not None


def test_mobilenet_loads():
    ms = _fresh_env("mobilenetv2", "cpu")
    bundle = ms.load_model("mobilenetv2")
    assert bundle is not None
    assert bundle["display_name"] == "MobileNetV2"
    assert bundle["classes"] == ["cardboard", "glass", "metal", "paper", "plastic", "trash"]


def test_corrupt_checkpoint_returns_none(tmp_path, monkeypatch):
    ms = _fresh_env("convnext", "cpu")
    bad = tmp_path / "bad.pth"
    bad.write_bytes(b"this is not a valid torch checkpoint")
    monkeypatch.setattr(ms, "checkpoint_path", lambda name: bad)
    ms.clear_cache()
    assert ms.load_model("convnext") is None


def test_corrupt_state_dict_returns_none(tmp_path, monkeypatch):
    import torch
    ms = _fresh_env("convnext", "cpu")
    bad = tmp_path / "bad2.pth"
    torch.save({"model_state_dict": {"not.a.real.key": torch.tensor([1.0])},
                "classes": ["cardboard", "glass", "metal", "paper", "plastic", "trash"]},
               bad)
    monkeypatch.setattr(ms, "checkpoint_path", lambda name: bad)
    ms.clear_cache()
    assert ms.load_model("convnext") is None


def test_cpu_fallback_when_cuda_unavailable(monkeypatch):
    ms = _fresh_env("convnext", "cpu")
    # Force CUDA to appear unavailable
    monkeypatch.setattr(ms.torch.cuda, "is_available", lambda: False)
    ms.clear_cache()
    bundle = ms.load_model("convnext")
    assert bundle is not None
    assert str(bundle["device"]) == "cpu"
