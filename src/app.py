import json
import logging
import sys
import time
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_from_directory
from werkzeug.exceptions import RequestEntityTooLarge

from .config import Config
from .inference.inference import predict
from .model_registry import ModelLoadError, ModelStore

DEBUG = "--debug" in sys.argv

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config.from_object(Config)
app.extensions["model_store"] = ModelStore()

METRICS_PATH = Path(__file__).resolve().parents[1] / "reports" / "metrics.json"
DOCS_DIR = Path(__file__).resolve().parents[1] / "docs"


@app.errorhandler(RequestEntityTooLarge)
def handle_request_too_large(_error):
    limit_mb = Config.MAX_CONTENT_LENGTH // (1024 * 1024)
    return (
        jsonify(
            {
                "success": False,
                "error": f"Файл слишком большой. Максимум {limit_mb} МБ.",
            }
        ),
        413,
    )


def load_metrics_document():
    try:
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, json.JSONDecodeError):
        logger.warning("Не удалось прочитать метрики: %s", METRICS_PATH, exc_info=True)
        return {}


def load_metrics():
    return load_metrics_document().get("models", {})


def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in Config.ALLOWED_EXTENSIONS
    )


@app.route("/")
def index():
    metrics = load_metrics()
    models_meta = [
        {"name": k, **v, "metrics": metrics.get(k)} for k, v in Config.MODELS.items()
    ]
    return render_template(
        "index.html", models=models_meta, default=Config.DEFAULT_MODEL
    )


@app.route("/docs")
def api_docs():
    return render_template("docs.html")


@app.route("/openapi.yaml")
def openapi_spec():
    return send_from_directory(DOCS_DIR, "openapi.yaml", mimetype="application/yaml")


@app.route("/health")
def health():
    return jsonify({"success": True})


@app.route("/models")
def models():
    document = load_metrics_document()
    metrics = document.get("models", {})
    if not isinstance(metrics, dict):
        metrics = {}

    models_meta = []
    for name in Config.MODELS:
        entry = metrics.get(name)
        if not isinstance(entry, dict):
            entry = {}
        models_meta.append(
            {
                "name": name,
                "macro_f1": entry.get("macro_f1"),
                "n": entry.get("n"),
            }
        )

    return jsonify(
        {
            "success": True,
            "dataset": document.get("dataset"),
            "models": models_meta,
        }
    )


@app.route("/predict", methods=["POST"])
def predict_endpoint():
    t_start = time.perf_counter()
    if "file" not in request.files:
        logger.warning("Запрос без файла")
        return jsonify({"success": False, "error": "Файл не передан"}), 400

    file = request.files["file"]
    if file.filename == "":
        logger.warning("Пустое имя файла")
        return jsonify({"success": False, "error": "Файл не выбран"}), 400

    if not allowed_file(file.filename):
        logger.warning(f"Недопустимое расширение: {file.filename}")
        return jsonify(
            {
                "success": False,
                "error": f"Разрешены только: {', '.join(Config.ALLOWED_EXTENSIONS)}",
            }
        ), 400

    model_name = request.form.get("model", Config.DEFAULT_MODEL)
    if model_name not in Config.MODELS:
        logger.warning(f"Неизвестная модель: {model_name}")
        return jsonify(
            {
                "success": False,
                "error": f"Неизвестная модель: {model_name}. "
                f"Доступны: {list(Config.MODELS.keys())}",
            }
        ), 400

    try:
        image_bytes = file.read()
        loaded = app.extensions["model_store"].get(model_name)
        t_infer = time.perf_counter()
        class_name, confidence, top3 = predict(image_bytes, loaded)
        infer_ms = (time.perf_counter() - t_infer) * 1000
    except ValueError:
        logger.exception("Не удалось прочитать изображение (модель=%s)", model_name)
        return (
            jsonify(
                {
                    "success": False,
                    "error": "Не удалось прочитать изображение",
                }
            ),
            400,
        )
    except ModelLoadError:
        logger.exception("Модель недоступна (модель=%s)", model_name)
        return (
            jsonify(
                {
                    "success": False,
                    "error": "Модель временно недоступна",
                }
            ),
            503,
        )
    except Exception:
        logger.exception("Ошибка инференса (модель=%s)", model_name)
        return (
            jsonify(
                {
                    "success": False,
                    "error": "Внутренняя ошибка сервера",
                }
            ),
            500,
        )

    total_ms = (time.perf_counter() - t_start) * 1000
    logger.info(
        f"predict | model={model_name} | file={file.filename} | "
        f"size={len(image_bytes)}B | pred={class_name} | "
        f"conf={confidence:.4f} | infer={infer_ms:.1f}ms | total={total_ms:.1f}ms"
    )
    return jsonify(
        {
            "success": True,
            "model": model_name,
            "prediction": class_name,
            "confidence": round(confidence, 4),
            "top3": top3,
        }
    )


if __name__ == "__main__":
    app.run(port=5000, debug=DEBUG)
