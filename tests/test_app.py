import io

import pytest

import src.app as app_module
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


def test_docs(client):
    response = client.get("/docs")
    assert response.status_code == 200
    assert "swagger-ui" in response.get_data(as_text=True)


def test_openapi_spec(client):
    response = client.get("/openapi.yaml")
    assert response.status_code == 200
    body = response.get_data(as_text=True)
    assert "openapi: 3.0.3" in body
    assert "/predict" in body


def test_models_returns_catalog_with_metrics(client, monkeypatch):
    monkeypatch.setattr(
        app_module,
        "load_metrics_document",
        lambda: {
            "dataset": "data/external_test",
            "models": {"simplecnn": {"macro_f1": 0.5, "n": 3}},
        },
    )

    response = client.get("/models")

    assert response.status_code == 200
    assert response.get_json() == {
        "success": True,
        "dataset": "data/external_test",
        "models": [
            {"name": "simplecnn", "macro_f1": 0.5, "n": 3},
            {"name": "resnet18", "macro_f1": None, "n": None},
            {"name": "efficientnet", "macro_f1": None, "n": None},
        ],
    }


def test_models_without_metrics_returns_nulls(client, monkeypatch):
    monkeypatch.setattr(app_module, "load_metrics_document", lambda: {})

    response = client.get("/models")
    data = response.get_json()

    assert response.status_code == 200
    assert data["dataset"] is None
    assert len(data["models"]) == len(Config.MODELS)
    assert all(
        model["macro_f1"] is None and model["n"] is None
        for model in data["models"]
    )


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
