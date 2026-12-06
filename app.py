from pathlib import Path
from uuid import uuid4

from flask import Flask, render_template, request, flash, url_for
from PIL import Image, ImageOps, UnidentifiedImageError

from recommendations.disposal_guide import DISPOSAL_GUIDE, estimate_impact
from services.history import init_db, add_record, get_history, get_stats
from services.model_service import (
    CLASSES,
    THRESHOLD,
    ALLOWED_EXTENSIONS,
    active_model_name,
    get_active_model,
    load_model,
    predict_image,
)


BASE = Path(__file__).resolve().parent
DB = BASE / "database" / "waste_history.db"
UPLOAD_DIR = BASE / "static" / "uploads"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.secret_key = "change-this-local-key"
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024


def _bundle():
    return get_active_model()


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

    bundle = _bundle()

    if request.method == "POST":
        file = request.files.get("image")

        if not file or not file.filename:
            flash("Choose an image first.")

        elif bundle is None:
            active = active_model_name()
            if active == "convnext":
                flash(
                    "Model weights missing. Copy the trained ConvNeXt checkpoint "
                    "into models/convnext_tiny_optimized.pth."
                )
            else:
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
                    result = predict_image(bundle, image)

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

    model_ready = bundle is not None
    model_name = bundle["display_name"] if bundle is not None else active_model_name()
    device = str(bundle["device"]) if bundle is not None else ""

    return render_template(
        "index.html",
        result=result,
        model_ready=model_ready,
        model_name=model_name,
        device=device,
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
    bundle = _bundle()
    return {
        "status": "ok",
        "model_loaded": bundle is not None,
        "model": bundle["display_name"] if bundle is not None else active_model_name(),
        "model_key": bundle["name"] if bundle is not None else active_model_name(),
        "device": str(bundle["device"]) if bundle is not None else "",
    }


if __name__ == "__main__":
    init_db(DB)
    load_model(active_model_name())
    app.run(host="127.0.0.1", port=5001, debug=False)
