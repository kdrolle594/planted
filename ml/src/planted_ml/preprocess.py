"""Image -> tensor preprocessing shared by training, export and the app.

`eval_tensor` is the contract the phone app reproduces; `preprocess_spec`
describes it for model-manifest.json.
"""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision import transforms as T

from planted_ml.config import ModelConfig


def _has_transparency(img: Image.Image) -> bool:
    return img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info)


def load_rgb(path: str | Path) -> Image.Image:
    """Open, apply EXIF orientation, composite any alpha onto white, return RGB."""
    with Image.open(path) as opened:
        img = ImageOps.exif_transpose(opened)
        if _has_transparency(img):
            rgba = img.convert("RGBA")
            canvas = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            img = Image.alpha_composite(canvas, rgba)
        img = img.convert("RGB")
        img.load()
    return img


def eval_tensor(img: Image.Image, cfg: ModelConfig) -> torch.Tensor:
    """Shorter side -> S (bilinear), center crop SxS, /255, normalize, CHW float32."""
    s = cfg.input_size
    w, h = img.size
    short = min(w, h)
    new_w = s if w <= h else round(w * s / short)
    new_h = s if h <= w else round(h * s / short)
    img = img.resize((new_w, new_h), Image.BILINEAR, reducing_gap=None)
    left = (new_w - s) // 2
    top = (new_h - s) // 2
    img = img.crop((left, top, left + s, top + s))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    mean = np.asarray(cfg.mean, dtype=np.float32)
    std = np.asarray(cfg.std, dtype=np.float32)
    arr = (arr - mean) / std
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1))).float()


def train_transform(cfg: ModelConfig) -> Callable[[Image.Image], torch.Tensor]:
    return T.Compose(
        [
            T.RandomResizedCrop(cfg.input_size, scale=(0.35, 1.0)),
            T.RandomHorizontalFlip(),
            T.ColorJitter(0.3, 0.3, 0.3, 0.05),
            T.RandomApply([T.GaussianBlur(5)], p=0.2),
            T.ToTensor(),
            T.Normalize(cfg.mean, cfg.std),
        ]
    )


def preprocess_spec(cfg: ModelConfig) -> dict:
    return {
        "resize": {"shorterSide": cfg.input_size, "filter": "bilinear"},
        "crop": "center",
        "scale": 1 / 255,
        "mean": list(cfg.mean),
        "std": list(cfg.std),
        "layout": "NCHW",
        "channels": "RGB",
        "orientation": "exif-applied",
    }
