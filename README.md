# Smart Waste Classifier 2.0

Upgraded Flask + MobileNetV2 project with disposal guidance, SQLite history, eco points and an illustrative CO2e estimate.

## Preserve your trained model
This ZIP does not include the model checkpoint trained on your Mac. Copy it from the existing project after extracting this ZIP:

```bash
cp ~/Desktop/Smart-Waste-Classifier/models/mobilenetv2_waste.pth models/
```

## Run
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python app.py
```
Open http://127.0.0.1:5001

## Features
- Six-class MobileNetV2 image classification.
- Generic disposal guidance for six TrashNet classes.
- SQLite local classification history.
- Engagement points (not environmental impact measurements).
- Dashboard with counts and recent classifications.
- CO2e estimates are illustrative only, using an assumed 50 g item and generic factors. Not a measured saving or lifecycle assessment.

## Important limitations
The existing model classifies an image as a whole and is intended for one dominant item. Multi-object detection is not implemented in this ZIP; it requires a separate detection model and suitable labelled data. Local disposal rules override generic advice. The classifier does not assess cleanliness, hazards or actual recyclability.
