# Smart Waste Classifier 2.0

An intelligent waste classification web application built with **Python, Flask, and MobileNetV2**. The system classifies waste images into six categories and provides disposal recommendations, classification history, and an interactive dashboard.

## Overview

Smart Waste Classifier 2.0 is an upgraded version of the original waste classification project. It combines deep learning-based image classification with practical waste management guidance to encourage responsible waste disposal.

## Key Features

- **Image Classification:** Classifies waste images into six categories using a fine-tuned MobileNetV2 model.
- **Disposal Recommendations:** Provides category-specific guidance for handling and disposing of waste.
- **Classification History:** Stores previous classification results locally using SQLite.
- **Eco Points System:** Rewards users with engagement points for classifying waste.
- **Interactive Dashboard:** Displays classification statistics, category-wise counts, and recent activity.
- **Classification Analysis:** Visualizes prediction probabilities to provide insights into model output.
- **CO₂e Estimation:** Displays illustrative carbon dioxide equivalent estimates based on assumed item weight and generic emission factors.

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

- **Programming Language:** Python
- **Backend:** Flask
- **Machine Learning:** PyTorch, Torchvision
- **Model Architecture:** MobileNetV2
- **Database:** SQLite
- **Frontend:** HTML, CSS, JavaScript
- **Visualization:** Chart.js

## Project Setup

### 1. Clone the repository

```bash
git clone <repository-url>
cd Smart-Waste-Classifier-2.0
```

### 2. Set up the virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add the trained model checkpoint

The trained model checkpoint is not included in the project ZIP. Copy the existing checkpoint into the `models/` directory:

```bash
cp ~/Desktop/Smart-Waste-Classifier/models/mobilenetv2_waste.pth models/
```

Ensure that the checkpoint filename matches the path expected by the application.

### 5. Run the application

```bash
python app.py
```

Open the application in your browser:

**http://127.0.0.1:5001**

## Model Performance

The improved MobileNetV2 model was evaluated on a held-out test set of 380 images.

| Evaluation Metric | Result |
|---|---:|
| Test Accuracy | 91.32% |
| Macro Precision | 91.32% |
| Macro Recall | 91.61% |
| Macro F1-Score | 91.24% |

The model was fine-tuned using the existing training dataset and evaluated using the same test split as the original model.

## Project Structure

```text
Smart-Waste-Classifier-2.0/
│
├── data/
│   ├── raw/
│   └── splits.csv
│
├── database/
├── models/
├── recommendations/
├── reports/
├── services/
│
├── static/
│   ├── css/
│   ├── js/
│   └── uploads/
│
├── templates/
│   ├── base.html
│   ├── index.html
│   ├── dashboard.html
│   └── history.html
│
├── app.py
├── train.py
├── train_improved.py
├── requirements.txt
└── README.md
```

## Limitations and Considerations

- The classifier predicts one dominant waste category for an entire image. Multi-object detection and individual object identification are not currently supported.
- Model predictions may be less reliable on complex images containing multiple waste materials, unusual backgrounds, or objects that differ significantly from the training dataset.
- Disposal recommendations are generic and should be adapted to local waste management and recycling regulations.
- The classifier does not independently determine material cleanliness, hazardous properties, or actual recyclability.
- Eco points are engagement indicators and do not represent measured environmental impact.
- CO₂e values are illustrative estimates based on an assumed item weight of 50 g and generic emission factors. They are not measured carbon savings or lifecycle assessment results.

## Future Improvements

- Object detection for images containing multiple waste materials.
- Improved generalization across real-world waste images.
- Integration of location-specific disposal guidelines.
- Expanded waste categories and classification datasets.

## Project Purpose

The project demonstrates how deep learning and web technologies can be combined to develop an accessible waste classification and disposal guidance application.

**Smart Waste Classifier 2.0** aims to make waste identification easier while promoting awareness of responsible waste segregation and disposal.