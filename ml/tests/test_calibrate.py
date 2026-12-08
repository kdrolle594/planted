import numpy as np
import pytest

from planted_ml.calibrate import choose_cutoff, ece, fit_temperature, predict_logits, softmax
from planted_ml.manifest import ManifestRow
from planted_ml.model import create_model


def _probs(conf: np.ndarray, top: np.ndarray, n_classes: int = 3) -> np.ndarray:
    """Probs whose top-1 is `top` with confidence `conf`; the rest goes to the next class."""
    p = np.zeros((len(conf), n_classes))
    for i, (c, t) in enumerate(zip(conf, top)):
        p[i, t] = c
        p[i, (t + 1) % n_classes] = 1.0 - c
    return p


def test_softmax_stable_and_temperature():
    p = softmax(np.array([[1000.0, 1001.0]]))
    assert np.isfinite(p).all() and p.sum() == pytest.approx(1.0)
    flat = softmax(np.array([[0.0, 2.0]]), temperature=2.0)
    assert flat[0, 1] == pytest.approx(softmax(np.array([[0.0, 1.0]]))[0, 1])


def test_temperature_recovers_overconfidence():
    rng = np.random.default_rng(0)
    n, c = 5000, 4
    logits = rng.normal(0, 1.5, size=(n, c))
    probs = softmax(logits)
    targets = np.array([rng.choice(c, p=p / p.sum()) for p in probs])
    t = fit_temperature(logits * 3.0, targets)
    assert t == pytest.approx(3.0, rel=0.05)


def test_ece_perfect_and_bad():
    n = 100
    perfect = _probs(np.ones(n), np.zeros(n, dtype=int), 2)
    assert ece(perfect, np.zeros(n, dtype=int)) == pytest.approx(0.0, abs=1e-6)
    bad = _probs(np.full(n, 0.9), np.zeros(n, dtype=int), 2)
    targets = np.array([0, 1] * (n // 2))
    assert ece(bad, targets) == pytest.approx(0.4, abs=1e-6)


def test_cutoff_reaches_target():
    # 40 rows at 0.6 (half right), 100 rows at 0.7 (95 right)
    conf = np.array([0.6] * 40 + [0.7] * 100)
    targets = np.array([0] * 20 + [1] * 20 + [0] * 95 + [1] * 5)
    probs = _probs(conf, np.zeros(len(conf), dtype=int))
    top = probs.argmax(1)
    # the construction: accepting everything at t=0.6 misses the target
    acc = probs.max(1) >= 0.6
    assert (top[acc] == targets[acc]).mean() < 0.90
    assert choose_cutoff(probs, targets, unsupported_index=2, accept_precision=0.90) == 0.7


def test_cutoff_counts_accepted_unsupported_as_wrong():
    conf = np.array([0.95] * 10 + [0.8] * 10)
    targets = np.array([0] * 10 + [2] * 10)  # the 0.8 rows are unsupported images called class 0
    probs = _probs(conf, np.zeros(20, dtype=int))
    assert choose_cutoff(probs, targets, unsupported_index=2, accept_precision=0.90) == 0.95


def test_cutoff_unreachable_returns_one():
    probs = _probs(np.full(10, 0.9), np.zeros(10, dtype=int))
    targets = np.ones(10, dtype=int)
    assert choose_cutoff(probs, targets, unsupported_index=2, accept_precision=0.90) == 1.0


def _rows(tmp_path, make_image, labels):
    rows = []
    for i, label in enumerate(labels):
        p = make_image(tmp_path / f"{i}.jpg", size=(40, 40))
        rows.append(ManifestRow(path=str(p), label=label, source="s", role="lab",
                                group=f"g{i}", split="test", sha1=str(i)))
    return rows


def test_predict_logits_shapes(tmp_path, make_image, tiny_cfg):
    import torch

    torch.manual_seed(0)
    model = create_model("mobilenetv3_small_050", 2, pretrained=False)
    rows = _rows(tmp_path, make_image, ["b", "a", "b"])
    logits, targets = predict_logits(model, rows, ["a", "b"], tiny_cfg)
    assert logits.shape == (3, 2) and logits.dtype == np.float32
    assert targets.tolist() == [1, 0, 1]


def test_predict_logits_unknown_label(tmp_path, make_image, tiny_cfg):
    model = create_model("mobilenetv3_small_050", 2, pretrained=False)
    rows = _rows(tmp_path, make_image, ["zzz"])
    with pytest.raises(ValueError, match="zzz"):
        predict_logits(model, rows, ["a", "b"], tiny_cfg)
