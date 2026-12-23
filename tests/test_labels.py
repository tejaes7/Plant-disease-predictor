"""Checks that the names shown on the site match what the model learned.

    pip install pytest httpx
    python -m pytest
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

import app as site  # noqa: E402

client = TestClient(site.app)


def test_names_are_in_the_order_the_model_learned():
    assert site.class_names == sorted(site.class_names)
    assert len(set(site.class_names)) == site.num_classes == 15


def test_a_blighted_tomato_leaf_is_not_called_healthy():
    photo = ROOT / "tests" / "tomato_late_blight.png"
    reply = client.post("/predict", files={"file": (photo.name, photo.read_bytes(), "image/png")})
    assert reply.status_code == 200
    assert reply.json()["prediction"] == "Tomato_Late_blight"


def test_a_healthy_pepper_leaf():
    photo = ROOT / "tests" / "pepper_healthy.png"
    reply = client.post("/predict", files={"file": (photo.name, photo.read_bytes(), "image/png")})
    assert reply.json()["prediction"] == "Pepper__bell___healthy"
