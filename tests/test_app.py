import io

import pytest

from src.app import app
from src.config import Config
from src.model_registry import ModelLoadError


class DummyStore:
    def get(self, name):
        return object()


class FailingStore:
    def get(self, name):
        raise ModelLoadError("weights are missing")


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


def test_predict_without_file(client):
    response = client.post("/predict")
    assert response.status_code == 400
    assert response.get_json() == {"success": False, "error": "Файл не передан"}


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.get_json() == {"success": True}


def test_models(client):
    response = client.get("/models")
    assert response.status_code == 200
    assert response.get_json() == {
        "success": True,
        "models": list(Config.MODELS.keys()),
    }


def test_predict_invalid_image_returns_400(client, monkeypatch):
    monkeypatch.setitem(app.extensions, "model_store", DummyStore())

    response = client.post(
        "/predict",
        data={"file": (io.BytesIO(b"not-an-image"), "bad.jpg"), "model": "simplecnn"},
    )

    assert response.status_code == 400
    assert response.get_json() == {
        "success": False,
        "error": "Не удалось прочитать изображение",
    }


def test_predict_missing_model_returns_503(client, monkeypatch):
    monkeypatch.setitem(app.extensions, "model_store", FailingStore())

    response = client.post(
        "/predict",
        data={"file": (io.BytesIO(b"not-an-image"), "bad.jpg"), "model": "simplecnn"},
    )

    assert response.status_code == 503
    assert response.get_json() == {
        "success": False,
        "error": "Модель временно недоступна",
    }


def test_predict_too_large_returns_json_413(client):
    response = client.post(
        "/predict",
        data={
            "file": (io.BytesIO(b"0" * (6 * 1024 * 1024)), "big.jpg"),
            "model": "simplecnn",
        },
    )

    assert response.status_code == 413
    assert response.is_json
    assert "слишком большой" in response.get_json()["error"]
