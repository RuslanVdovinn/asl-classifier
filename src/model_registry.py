import threading
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import nn
from torchvision import models

from .config import Config
from .data.transforms import get_transforms
from .models.simple_cnn import SimpleCNN


class ModelLoadError(RuntimeError):
    pass


def build_resnet18(num_classes=29):
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def build_efficientnet_b0(num_classes=29):
    model = models.efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


BUILDERS = {
    "simplecnn": SimpleCNN,
    "resnet18": build_resnet18,
    "efficientnet": build_efficientnet_b0,
}

if set(BUILDERS) != set(Config.MODELS):
    raise RuntimeError("BUILDERS и Config.MODELS расходятся")


@dataclass(frozen=True)
class LoadedModel:
    name: str
    model: nn.Module
    transform: Callable
    class_names: tuple[str, ...]


def _resolve_metadata(name: str, checkpoint: dict) -> dict:
    meta = Config.MODELS[name]
    raw_names = checkpoint.get("class_names", Config.CLASS_NAMES)
    if not isinstance(raw_names, (list, tuple)):
        raise ModelLoadError(f"Некорректный class_names в чекпоинте '{name}'")

    class_names = tuple(raw_names)
    if len(class_names) != Config.NUM_CLASSES:
        raise ModelLoadError(
            f"В чекпоинте '{name}' {len(class_names)} классов, "
            f"ожидается {Config.NUM_CLASSES}"
        )

    img_size = checkpoint.get("img_size", meta["img_size"])
    if not isinstance(img_size, int) or img_size <= 0:
        raise ModelLoadError(f"Некорректный img_size в чекпоинте '{name}'")

    return {
        "class_names": class_names,
        "img_size": img_size,
        "mean": checkpoint.get("mean", meta["mean"]),
        "std": checkpoint.get("std", meta["std"]),
        "transform": checkpoint.get("transform", meta["transform"]),
    }


def load_model(name: str) -> LoadedModel:
    meta = Config.MODELS[name]
    model = BUILDERS[name](Config.NUM_CLASSES)

    try:
        checkpoint = torch.load(
            meta["path"], map_location=Config.DEVICE, weights_only=True
        )
        model.load_state_dict(checkpoint["model_state_dict"])
    except FileNotFoundError as exc:
        raise ModelLoadError(
            f"Веса модели '{name}' не найдены: {meta['path']}"
        ) from exc
    except Exception as exc:
        raise ModelLoadError(f"Не удалось загрузить модель '{name}': {exc}") from exc

    metadata = _resolve_metadata(name, checkpoint)
    transform = get_transforms(
        model_type=metadata["transform"],
        img_size=metadata["img_size"],
        mean=metadata["mean"],
        std=metadata["std"],
    )[1]

    print(f"Загружена модель '{name}' ({meta['label']})")
    return LoadedModel(
        name=name,
        model=model.to(Config.DEVICE).eval(),
        transform=transform,
        class_names=metadata["class_names"],
    )


class ModelStore:
    def __init__(self, loader=load_model):
        self._loader = loader
        self._models = {}
        self._lock = threading.Lock()

    def get(self, name: str) -> LoadedModel:
        model = self._models.get(name)
        if model is not None:
            return model

        with self._lock:
            model = self._models.get(name)
            if model is None:
                model = self._loader(name)
                self._models[name] = model

        return model
