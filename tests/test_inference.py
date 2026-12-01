import io

import pytest
from PIL import Image

from src.inference.inference import load_image


def test_load_image_applies_exif_orientation():
    image = Image.new("RGB", (10, 20), "white")
    exif = image.getexif()
    exif[274] = 6
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", exif=exif)

    loaded = load_image(buffer.getvalue())

    assert loaded.size == (20, 10)


def test_load_image_rejects_too_many_pixels():
    image = Image.new("1", (8000, 8000), 1)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")

    with pytest.raises(ValueError):
        load_image(buffer.getvalue())


def test_load_image_rejects_invalid_bytes():
    with pytest.raises(ValueError):
        load_image(b"not an image")
