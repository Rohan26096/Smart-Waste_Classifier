# Smart Waste Classifier

An intelligent waste classification web application built with **Python, Flask, and PyTorch**.
The system classifies waste images into six categories and provides disposal
recommendations, classification history, and an interactive dashboard.

The application supports two model architectures:

- **ConvNeXt-Tiny** (primary, default when its checkpoint is available)
- **MobileNetV2** (fallback, selectable via environment variable)

## Overview

Smart Waste Classifier combines deep learning-based image classification with practical
waste management guidance to encourage responsible waste disposal. Users upload an image
of a single waste item; the application predicts a category, shows confidence scores,
provides disposal guidance, estimates an illustrative CO₂e impact, and records the result
in a local SQLite history.

## Key Features

- **Image Classification:** Classifies waste images into six categories.
- **Dual-Model Support:** ConvNeXt-Tiny (primary) with MobileNetV2 fallback.
- **Model Selection:** Choose the active model through `WASTE_MODEL`.
- **Disposal Recommendations:** Category-specific guidance for handling and disposal.
- **Classification History:** Stores previous results locally using SQLite.
- **Eco Points System:** Rewards users with engagement points for classifying waste.
- **Interactive Dashboard:** Displays classification statistics, category counts, recent activity.
- **Probability Analysis:** Visualizes per-class prediction probabilities.
- **CO₂e Estimation:** Illustrative carbon dioxide equivalent estimates.
- **Safe Upload Validation:** Validates uploaded files as images before processing.

## Supported Waste Categories

| Category | Description |
|---|---|
| Cardboard | Cardboard packaging and boxes |
| Glass | Glass bottles and containers |
| Metal | Metal cans and objects |
| Paper | Paper-based materials |
| Plastic | Plastic bottles and packaging |
| Trash | General non-recyclable waste |

## Technology Stack

- **Programming Language:** Python 3.12
- **Backend:** Flask
- **Machine Learning:** PyTorch, TorchVision
- **Model Architectures:** ConvNeXt-Tiny, MobileNetV2
- **Database:** SQLite
- **Frontend:** HTML, CSS, JavaScript (Chart.js)

## Project Structure

```text
Smart-Waste-Classifier/
|
|-- app.py
|-- services/
|   |-- history.py
|   |-- model_service.py
|-- recommendations/
|   |-- disposal_guide.py
|-- templates/
|-- static/
|   |-- css/
|   |-- uploads/
|-- models/
|-- data/
|   |-- raw/
|   |-- splits.csv
|-- reports/
|-- tests/
|-- requirements.txt
|-- README.md
```

## Application Architecture

- `app.py` handles Flask routes, request validation, history recording, and rendering.
- `services/model_service.py` loads and caches model checkpoints, builds preprocessing
  transforms, and runs inference.
- `services/history.py` manages the SQLite database for classification history.
- `recommendations/disposal_guide.py` provides category-specific disposal guidance.
- Templates render the upload form, results, dashboard, and history views.

The active model is selected once per process and cached; the checkpoint is not reloaded
on every prediction.

## Dataset

- Total images: 2,527
- Classes: 6 (cardboard, glass, metal, paper, plastic, trash)
- Split: `data/splits.csv` (fixed stratified 70/15/15 split: 1768 train / 379 val / 380 test)
- The split file is reused as-is; no split is regenerated.

## Training Pipeline

Both models are fine-tuned on the same fixed split using ImageNet normalization
(mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`).

- **ConvNeXt-Tiny** (`train_convnext_optimized.py`):
  - Eval preprocessing: resize to 256x256, center crop to 224x224.
  - CUDA mixed precision (FP16) and channels-last memory format on GPU.
  - Early stopping on validation macro F1.
- **MobileNetV2** (`train.py`, `train_improved.py`):
  - Eval preprocessing: resize to 224x224.
  - Baseline and improved variants.

## Model Performance

### ConvNeXt-Tiny (verified)

| Evaluation Metric | Result |
|---|---:|
| Test Accuracy | 95.53% |
| Macro Precision | 95.72% |
| Macro Recall | 95.34% |
| Macro F1-Score | 95.42% |
| Test Samples | 380 |
| Best Validation Macro F1 | 93.35% |
| Training Time | 482.82 s |
| Approx. Avg. Inference | 2.4 ms (GPU, batched) |
| Checkpoint Size | 106.21 MB |
| Training Hardware | NVIDIA GeForce RTX 4060 Laptop GPU (CUDA 13.2) |

Measured inference latency on this machine (approximate, not a formal benchmark):

| Measurement | Result |
|---|---:|
| GPU, single image (warm) | ~13-15 ms |
| GPU, batch of 32 (per image) | ~2.06 ms |
| CPU, end-to-end single image | ~80 ms |
| CPU, model-only single image | ~88 ms |

The CPU end-to-end and CPU model-only figures were collected under different timing
conditions (different warm-up and iteration counts) and are not directly comparable.
Model-only inference is not inherently slower than end-to-end inference.

Checkpoint file: `models/convnext_tiny_optimized.pth`
(reported metrics from `reports/convnext_tiny_optimized_metrics.json`).

### MobileNetV2 (improved)

| Evaluation Metric | Result |
|---|---:|
| Test Accuracy | 91.32% |
| Macro Precision | 91.32% |
| Macro Recall | 91.61% |
| Macro F1-Score | 91.24% |

Checkpoint file: `models/mobilenetv2_waste.pth`.

Reproducing the ConvNeXt checkpoint on the existing test split (FP32, this machine)
gives approximately 95.79% accuracy and 95.93% macro F1, i.e. +0.26 percentage points
versus the reported training-time (FP16) result. The difference is within numerical
and decoding tolerance and is reported honestly; no tuning was performed against the
test split.

## GPU and CPU Setup

### Environment creation

```bash
python -m venv .venv-convnext
# Windows
.venv-convnext\\Scripts\\activate
# macOS/Linux
source .venv-convnext/bin/activate
```

### Dependency installation

```bash
pip install -r requirements.txt
```

ConvNeXt inference requires `torch` and `torchvision` with CUDA support for GPU
acceleration. CPU inference works without CUDA.

### Launch the application

```bash
python app.py
```

Open the application in your browser:

**http://127.0.0.1:5001**

## Model Selection

Set the `WASTE_MODEL` environment variable before launching:

```bash
# ConvNeXt-Tiny (default)
WASTE_MODEL=convnext python app.py

# MobileNetV2 fallback
WASTE_MODEL=mobilenetv2 python app.py
```

On Windows (cmd):

```cmd
set WASTE_MODEL=convnext
python app.py
```

ConvNeXt is the default when its checkpoint is available; otherwise the application
falls back to MobileNetV2 if that checkpoint exists.

To force CPU inference (useful for testing):

```bash
WASTE_DEVICE=cpu python app.py
```

## Checkpoint

The trained ConvNeXt checkpoint (`models/convnext_tiny_optimized.pth`, ~106 MB) is a
separate artifact and is not necessarily committed to the repository. Copy it into the
`models/` directory before running the application with ConvNeXt. The trained
checkpoint is a separate artifact; its filename must match exactly.

MobileNetV2 checkpoints (`models/mobilenetv2_waste.pth`) are also separate artifacts.

## Screenshots

Screenshots are not included in this repository. Suggested placeholders:

- `docs/screenshots/classifier.png` — main classification page
- `docs/screenshots/result.png` — classification result with probabilities
- `docs/screenshots/dashboard.png` — activity dashboard
- `docs/screenshots/history.png` — classification history

## Testing

Run the test suite:

```bash
WASTE_DEVICE=cpu WASTE_MODEL=convnext python -m pytest tests/ -q
```

Tests cover checkpoint loading, class ordering, inference on valid images, invalid
upload rejection, missing checkpoint handling, CPU inference, model selection, routes,
and history preservation. A temporary database is used; the existing database is not
modified.

## Limitations

- The classifier predicts one dominant waste category for an entire image. Multi-object
  detection is not supported.
- Predictions may be less reliable on complex images with multiple materials or
  unusual backgrounds.
- Disposal recommendations are generic and should be adapted to local regulations.
- CO₂e values are illustrative estimates, not measured savings.
- The ConvNeXt checkpoint is a large separate artifact (~106 MB).
- Reproduced metrics may differ slightly from reported training-time metrics due to
  numerical precision and image decoding.

## Future Improvements

- Object detection for images containing multiple waste materials.
- Improved generalization across real-world waste images.
- Location-specific disposal guidelines.
- Expanded waste categories and datasets.

## Project Purpose

The project demonstrates how deep learning and web technologies can be combined to
develop an accessible waste classification and disposal guidance application.