import os
import sys
from pathlib import Path
from io import BytesIO

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("WASTE_DEVICE", "cpu")
os.environ.setdefault("WASTE_MODEL", "convnext")


@pytest.fixture
def client(tmp_path, monkeypatch):
    import app as app_module
    test_db = tmp_path / "test.db"
    monkeypatch.setattr(app_module, "DB", test_db)
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    monkeypatch.setattr(app_module, "UPLOAD_DIR", upload_dir)
    app_module.app.config["TESTING"] = True
    from services.history import init_db
    init_db(test_db)
    with app_module.app.test_client() as c:
        yield c, app_module, test_db, upload_dir


def test_health_route(client):
    c, app_module, db, uploads = client
    resp = c.get("/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "ok"
    assert "model" in data


def test_index_get(client):
    c, app_module, db, uploads = client
    resp = c.get("/")
    assert resp.status_code == 200


def test_dashboard_history_routes(client):
    c, app_module, db, uploads = client
    assert c.get("/dashboard").status_code == 200
    assert c.get("/history").status_code == 200


def test_upload_valid_image(client):
    c, app_module, db, uploads = client
    img_path = ROOT / "data/raw/cardboard/cardboard1.jpg"
    with open(img_path, "rb") as f:
        data = {"image": (f, "cardboard1.jpg")}
        resp = c.post("/", data=data, content_type="multipart/form-data")
    assert resp.status_code == 200
    assert b"confidence" in resp.data.lower() or b"Classification" in resp.data


def test_upload_invalid_extension(client):
    c, app_module, db, uploads = client
    data = {"image": (BytesIO(b"not an image"), "file.txt")}
    resp = c.post("/", data=data, content_type="multipart/form-data")
    assert resp.status_code == 200
    assert b"JPG, PNG or WEBP" in resp.data or b"Choose an image" in resp.data


def test_upload_invalid_image_bytes(client):
    c, app_module, db, uploads = client
    data = {"image": (BytesIO(b"fake image bytes"), "fake.jpg")}
    resp = c.post("/", data=data, content_type="multipart/form-data")
    assert resp.status_code == 200
    assert b"Invalid image" in resp.data or b"Unable to process" in resp.data


def test_no_unexpected_db_modifications_on_get(client):
    c, app_module, db, uploads = client
    from services.history import get_history
    before = get_history(db, 100)
    c.get("/dashboard")
    c.get("/history")
    after = get_history(db, 100)
    assert before == after


def test_history_preserved_after_classification(client):
    c, app_module, db, uploads = client
    from services.history import get_history
    before_count = len(get_history(db, 100))
    img_path = ROOT / "data/raw/cardboard/cardboard1.jpg"
    with open(img_path, "rb") as f:
        c.post("/", data={"image": (f, "cardboard1.jpg")}, content_type="multipart/form-data")
    after_count = len(get_history(db, 100))
    assert after_count >= before_count
