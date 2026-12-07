import pytest

from planted_ml.dataset import ManifestDataset, class_weights
from planted_ml.manifest import ManifestRow
from planted_ml.preprocess import eval_tensor


def _row(path, label, split="train"):
    return ManifestRow(
        path=str(path), label=label, source="s", role="train", group="g", split=split, sha1="x"
    )


def _rows(tmp_path, make_image, labels_splits):
    return [
        _row(make_image(tmp_path / f"{i}.jpg"), label, split)
        for i, (label, split) in enumerate(labels_splits)
    ]


def test_dataset_items_and_weights(tmp_path, make_image, tiny_cfg):
    rows = _rows(tmp_path, make_image, [("a", "train")] * 4 + [("b", "train")])
    labels = ["a", "b"]
    ds = ManifestDataset(rows, labels, lambda img: eval_tensor(img, tiny_cfg))
    assert len(ds) == 5
    x, y = ds[4]
    assert tuple(x.shape) == (3, 32, 32)
    assert y == 1
    assert ds[0][1] == 0

    w = class_weights(rows, labels)
    assert w.mean().item() == pytest.approx(1.0)
    assert (w[0] / w[1]).item() == pytest.approx(0.5)


def test_unknown_label_rejected(tmp_path, make_image, tiny_cfg):
    rows = _rows(tmp_path, make_image, [("zzz", "train")])
    with pytest.raises(ValueError, match="zzz"):
        ManifestDataset(rows, ["a"], lambda img: eval_tensor(img, tiny_cfg))


def test_class_weights_count_train_only(tmp_path, make_image):
    rows = _rows(tmp_path, make_image, [("a", "train"), ("b", "train"), ("b", "val"), ("b", "val")])
    w = class_weights(rows, ["a", "b"])
    assert w[0].item() == pytest.approx(w[1].item())


def test_class_weights_missing_train_label(tmp_path, make_image):
    rows = _rows(tmp_path, make_image, [("a", "train"), ("b", "val")])
    with pytest.raises(ValueError, match="b"):
        class_weights(rows, ["a", "b"])
