import io

import torch
import torch.nn.functional as F
from PIL import Image, ImageOps, UnidentifiedImageError

from ..config import Config
from ..model_registry import LoadedModel


def load_image(image_bytes: bytes) -> Image.Image:
    try:
        with Image.open(io.BytesIO(image_bytes)) as image:
            if image.width * image.height > Config.MAX_IMAGE_PIXELS:
                raise ValueError(
                    f"Изображение слишком большое: {image.width}×{image.height} "
                    f"(максимум {Config.MAX_IMAGE_PIXELS} пикселей)"
                )
            return ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as e:
        raise ValueError(f"Не удалось открыть изображение: {e}")


def predict(image_bytes: bytes, loaded: LoadedModel):
    image = load_image(image_bytes)
    tensor = loaded.transform(image).unsqueeze(0).to(Config.DEVICE)

    with torch.no_grad():
        outputs = loaded.model(tensor)
        probs = F.softmax(outputs, dim=1)

    top3_prob, top3_idx = torch.topk(probs, k=3, dim=1)
    top3_prob = top3_prob.cpu().numpy()[0]
    top3_idx = top3_idx.cpu().numpy()[0]

    results = [
        {"class": loaded.class_names[idx], "probability": float(prob)}
        for idx, prob in zip(top3_idx, top3_prob)
    ]
    return results[0]["class"], results[0]["probability"], results
