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
    # 40 rows at 0.6 (half right), 100 at 0.7 (95 right), 20 at 0.9 (all right).
    # 0.7 and 0.9 both qualify; the answer must be the smaller one.
    conf = np.array([0.6] * 40 + [0.7] * 100 + [0.9] * 20)
    targets = np.array([0] * 20 + [1] * 20 + [0] * 95 + [1] * 5 + [0] * 20)
    probs = _probs(conf, np.zeros(len(conf), dtype=int))
    top = probs.argmax(1)
    # the construction: accepting everything at t=0.6 misses the target
    acc = probs.max(1) >= 0.6
    assert (top[acc] == targets[acc]).mean() < 0.90
    # and t=0.9 also qualifies, so "smallest" is distinguishable from "largest"
    acc9 = probs.max(1) >= 0.9
    assert (top[acc9] == targets[acc9]).mean() >= 0.90
    assert choose_cutoff(probs, targets, unsupported_index=2, accept_precision=0.90) == 0.7


def test_cutoff_counts_accepted_unsupported_as_wrong():
    # 0.8 rows are unsupported images called class 0 (wrong); 0.95 and 0.99 both qualify.
    conf = np.array([0.8] * 10 + [0.95] * 10 + [0.99] * 10)
    targets = np.array([2] * 10 + [0] * 20)
    probs = _probs(conf, np.zeros(30, dtype=int))
    assert choose_cutoff(probs, targets, unsupported_index=2, accept_precision=0.90) == 0.95


def test_cutoff_ignores_rows_predicted_unsupported():
    # supported: 10 at 0.6 (5 right), 10 at 0.9 (all right).
    # 40 rows with top-1 == unsupported at 0.55, target unsupported (they "match" if counted).
    top = np.array([0] * 20 + [2] * 40)
    conf = np.array([0.6] * 10 + [0.9] * 10 + [0.55] * 40)
    targets = np.array([0] * 5 + [1] * 5 + [0] * 10 + [2] * 40)
    probs = _probs(conf, top)
    # sanity: counting the unsupported-top rows as accepted would let t=0.55 pass
    right = probs.argmax(1) == targets
    assert right[conf >= 0.55].mean() >= 0.90
    assert choose_cutoff(probs, targets, unsupported_index=2, accept_precision=0.90) == 0.9


def test_cutoff_unreachable_returns_one():
    probs = _probs(np.full(10, 0.9), np.zeros(10, dtype=int))
    targets = np.ones(10, dtype=int)
    assert choose_cutoff(probs, targets, unsupported_index=2, accept_precision=0.90) == 1.0


def test_ece_confidence_one_with_errors():
    n = 10
    probs = _probs(np.ones(n), np.zeros(n, dtype=int), 2)
    targets = np.array([0] * 5 + [1] * 5)
    assert ece(probs, targets) == pytest.approx(0.5, abs=1e-6)


def test_ece_bin_edges_are_upper_inclusive():
    # bins=3: (0,1/3], (1/3,2/3], (2/3,1]. Confidence exactly 1/3 is bin 0; 0.34 is bin 1.
    third = np.tile([1 / 3, 1 / 3, 1 / 3], (4, 1))
    p34 = np.tile([0.34, 0.33, 0.33], (4, 1))
    probs = np.vstack([third, p34])
    targets = np.array([0, 1, 1, 1] + [0, 0, 0, 1])
    # (0,1] binning: bin0 acc 0.25 conf 1/3 -> 0.5*|0.25-0.33333| = 0.0416667
    #                bin1 acc 0.75 conf 0.34 -> 0.5*|0.75-0.34|   = 0.205
    #                total 0.2466667
    # [0,1) binning would put all 8 in one bin: acc 0.5, conf 0.336667 -> 0.1633333
    assert ece(probs, targets, bins=3) == pytest.approx(0.2466667, abs=1e-6)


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
