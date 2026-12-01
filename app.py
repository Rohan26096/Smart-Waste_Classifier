
from pathlib import Path
from uuid import uuid4

import torch
from flask import Flask, render_template, request, flash, url_for
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import models, transforms

from recommendations.disposal_guide import DISPOSAL_GUIDE, estimate_impact
from services.history import init_db, add_record, get_history, get_stats


BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "models" / "mobilenetv2_waste.pth"
DB = BASE / "database" / "waste_history.db"
UPLOAD_DIR = BASE / "static" / "uploads"

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
THRESHOLD = 0.60
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)

app = Flask(__name__)
app.secret_key = "change-this-local-key"
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024

prep = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

model = None


def load_model():
    global model

    if not MODEL_PATH.exists():
        return False

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=False
    )

    net = models.mobilenet_v2(weights=None)
    net.classifier[1] = torch.nn.Linear(net.last_channel, 6)

    net.load_state_dict(checkpoint["model_state_dict"])
    model = net.to(device).eval()

    return True


def predict(img):
    with torch.no_grad():
        probs = torch.softmax(
            model(
                prep(img.convert("RGB"))
                .unsqueeze(0)
                .to(device)
            ),
            dim=1
        )[0]

    conf, idx = probs.max(0)
    category = CLASSES[int(idx)]

    return {
        "raw_class": category,
        "confidence": round(float(conf) * 100, 2),
        "is_confident": float(conf) >= THRESHOLD,
        "scores": sorted(
            [
                {
                    "class": cls.title(),
                    "probability": round(float(prob) * 100, 2)
                }
                for cls, prob in zip(CLASSES, probs.cpu())
            ],
            key=lambda item: item["probability"],
            reverse=True
        )
    }


def save_uploaded_image(file):
    """Validate and save an uploaded image as a uniquely named JPEG."""

    original_name = file.filename or ""
    extension = Path(original_name).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise ValueError("Please upload a JPG, PNG or WEBP image.")

    try:
        # Verify that the uploaded file is a valid image.
        file.stream.seek(0)
        with Image.open(file.stream) as check:
            check.verify()

        # Reopen it after verification and normalize its orientation.
        file.stream.seek(0)
        with Image.open(file.stream) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")

            filename = f"{uuid4().hex}.jpg"
            destination = UPLOAD_DIR / filename

            image.save(destination, format="JPEG", quality=90, optimize=True)

        return filename

    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Invalid image file. Please choose another image.") from exc


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    uploaded_image_url = None

    if request.method == "POST":
        file = request.files.get("image")

        if not file or not file.filename:
            flash("Choose an image first.")

        elif model is None:
            flash(
                "Model weights missing. Copy your trained checkpoint "
                "into models/mobilenetv2_waste.pth."
            )

        else:
            try:
                # Save the uploaded image so it survives the page reload.
                image_filename = save_uploaded_image(file)

                image_path = UPLOAD_DIR / image_filename

                with Image.open(image_path) as uploaded_image:
                    image = uploaded_image.convert("RGB")
                    result = predict(image)

                uploaded_image_url = url_for(
                    "static",
                    filename=f"uploads/{image_filename}"
                )

                if result["is_confident"]:
                    category = result["raw_class"]
                    impact = estimate_impact(category)
                    points = 10 if category != "trash" else 2

                    add_record(
                        DB,
                        category,
                        result["confidence"],
                        points,
                        impact["estimated_kg_co2e_avoided"]
                    )

                    result.update(
                        guide=DISPOSAL_GUIDE[category],
                        impact=impact,
                        points=points
                    )

            except ValueError as exc:
                flash(str(exc))

            except (UnidentifiedImageError, OSError):
                flash("Unable to process this image. Please try another.")

    return render_template(
        "index.html",
        result=result,
        model_ready=model is not None,
        uploaded_image_url=uploaded_image_url
    )


@app.route("/dashboard")
def dashboard():
    return render_template(
        "dashboard.html",
        stats=get_stats(DB),
        history=get_history(DB, 10)
    )


@app.route("/history")
def history():
    return render_template(
        "history.html",
        records=get_history(DB, 100)
    )


@app.route("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "device": str(device)
    }


if __name__ == "__main__":
    init_db(DB)
    load_model()
    app.run(host="127.0.0.1", port=5001, debug=False)
