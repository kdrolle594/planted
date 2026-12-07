import dataclasses
from pathlib import Path

import pytest
from PIL import Image

from planted_ml.config import REPO_ROOT, load_config


@pytest.fixture
def make_image():
    def _make(path, size=(300, 200), color=(120, 160, 90), exif_orientation=None) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        img = Image.new("RGB", size, color)
        kwargs = {}
        if exif_orientation is not None:
            exif = img.getexif()
            exif[0x0112] = exif_orientation
            kwargs["exif"] = exif
        img.save(path, "JPEG", **kwargs)
        return path

    return _make


@pytest.fixture
def tiny_cfg():
    return dataclasses.replace(
        load_config(REPO_ROOT / "ml/configs/fruit.toml"),
        epochs=2,
        batch_size=4,
        min_images_per_class=2,
        input_size=32,
        backbones=("mobilenetv3_small_050",),
    )
