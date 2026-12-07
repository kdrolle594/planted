import numpy as np
import pytest
from PIL import Image

from planted_ml.preprocess import eval_tensor, load_rgb, preprocess_spec, train_transform


def _quadrants(size=(300, 200)) -> Image.Image:
    w, h = size
    img = Image.new("RGB", size)
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]
    for i, (x0, y0) in enumerate([(0, 0), (w // 2, 0), (0, h // 2), (w // 2, h // 2)]):
        img.paste(colors[i], (x0, y0, x0 + w // 2, y0 + h // 2))
    return img


def test_exif_rotated_matches_upright(tmp_path):
    upright = _quadrants((300, 200))
    stored = upright.transpose(Image.Transpose.ROTATE_90)  # 200x300 stored pixels
    exif = stored.getexif()
    exif[0x0112] = 6
    path = tmp_path / "rot.jpg"
    stored.save(path, "JPEG", quality=100, subsampling=0, exif=exif)
    loaded = load_rgb(path)
    assert loaded.size == (300, 200)
    diff = np.abs(np.asarray(loaded, dtype=float) - np.asarray(upright, dtype=float))
    assert diff.mean() < 3


def test_eval_tensor_shape_and_values(tiny_cfg):
    t = eval_tensor(Image.new("RGB", (300, 200), (255, 0, 0)), tiny_cfg)
    assert tuple(t.shape) == (3, 32, 32)
    assert str(t.dtype) == "torch.float32"
    mean, std = tiny_cfg.mean, tiny_cfg.std
    assert np.allclose(t[0].numpy(), (1 - mean[0]) / std[0], atol=1e-5)
    assert np.allclose(t[1].numpy(), (0 - mean[1]) / std[1], atol=1e-5)


def test_center_crop_is_centered(tiny_cfg):
    img = Image.new("RGB", (96, 32))
    img.paste((255, 0, 0), (0, 0, 32, 32))
    img.paste((0, 255, 0), (32, 0, 64, 32))
    img.paste((0, 0, 255), (64, 0, 96, 32))
    t = eval_tensor(img, tiny_cfg)
    mean, std = tiny_cfg.mean, tiny_cfg.std
    center = t[:, 16, 16].numpy()
    expected = [((0 if c != 1 else 1) - mean[c]) / std[c] for c in range(3)]
    assert np.allclose(center, expected, atol=1e-5)


def test_transparent_png_on_white(tmp_path):
    path = tmp_path / "t.png"
    Image.new("RGBA", (20, 10), (0, 0, 0, 0)).save(path)
    arr = np.asarray(load_rgb(path))
    assert arr.shape == (10, 20, 3)
    assert (arr == 255).all()


def test_palette_transparency_on_white(tmp_path):
    path = tmp_path / "p.png"
    img = Image.new("P", (8, 8), 0)
    img.putpalette([0, 0, 0] * 256)
    img.info["transparency"] = 0
    img.save(path, transparency=0)
    assert (np.asarray(load_rgb(path)) == 255).all()


def test_load_rgb_releases_file(tmp_path, make_image):
    path = make_image(tmp_path / "a.jpg")
    img = load_rgb(path)
    path.unlink()  # fails on Windows if the handle is still open
    assert img.mode == "RGB"


def test_preprocess_spec(tiny_cfg):
    spec = preprocess_spec(tiny_cfg)
    assert spec == {
        "resize": {"shorterSide": 32, "filter": "bilinear"},
        "crop": "center",
        "scale": 1 / 255,
        "mean": list(tiny_cfg.mean),
        "std": list(tiny_cfg.std),
        "layout": "NCHW",
        "channels": "RGB",
        "orientation": "exif-applied",
    }


def test_train_transform_output(tiny_cfg):
    t = train_transform(tiny_cfg)(Image.new("RGB", (80, 60), (10, 200, 30)))
    assert tuple(t.shape) == (3, 32, 32)
    assert str(t.dtype) == "torch.float32"


@pytest.mark.parametrize("size", [(300, 200), (200, 300), (32, 32)])
def test_eval_tensor_any_aspect(tiny_cfg, size):
    assert tuple(eval_tensor(Image.new("RGB", size), tiny_cfg).shape) == (3, 32, 32)
