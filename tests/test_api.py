from fastapi.testclient import TestClient

from src.api import app
from pathlib import Path

client = TestClient(app)


def test_health_endpoint() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
    }


def test_model_info_endpoint() -> None:
    response = client.get("/model-info")

    assert response.status_code == 200

    data = response.json()

    assert data["model_name"] == "ConvNeXt-Tiny"
    assert data["num_classes"] == 101
    assert data["input_size"] == 224
    assert data["top_k"] == 5
    assert data["device"] in {"cpu", "mps", "cuda"}


def test_predict_endpoint_with_valid_image() -> None:
    image_path = Path("p.png")

    with image_path.open("rb") as image_file:
        response = client.post(
            "/predict",
            files={
                "file": (
                    image_path.name,
                    image_file,
                    "image/png",
                )
            },
        )

    assert response.status_code == 200

    data = response.json()

    assert "predicted_class" in data
    assert "confidence" in data
    assert "top_k" in data

    assert isinstance(data["predicted_class"], str)
    assert 0.0 <= data["confidence"] <= 1.0
    assert len(data["top_k"]) == 5


def test_predict_endpoint_with_invalid_file() -> None:
    response = client.post(
        "/predict",
        files={
            "file": (
                "not_an_image.txt",
                b"This is not an image.",
                "text/plain",
            )
        },
    )

    assert response.status_code == 400
    assert response.json() == {
        "detail": "The uploaded file is not a valid image.",
    }


def test_readiness_endpoint() -> None:
    response = client.get("/ready")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ready",
        "model_loaded": True,
    }
