"""Temperature scaling, calibration error and the "not sure" cutoff."""

import numpy as np
import torch

from planted_ml.config import ModelConfig
from planted_ml.manifest import ManifestRow
from planted_ml.preprocess import eval_tensor, load_rgb

_BATCH = 32


def predict_logits(
    model: torch.nn.Module,
    rows: list[ManifestRow],
    labels: list[str],
    cfg: ModelConfig,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """Logits [N, C] float32 and integer targets [N] for `rows`, using eval preprocessing."""
    targets = []
    for row in rows:
        if row.label not in labels:
            raise ValueError(f"label {row.label!r} (row {row.path}) is not in labels")
        targets.append(labels.index(row.label))
    model = model.to(device).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(rows), _BATCH):
            batch = torch.stack([eval_tensor(load_rgb(r.path), cfg) for r in rows[i : i + _BATCH]])
            out.append(model(batch.to(device)).float().cpu().numpy())
    n_classes = len(labels)
    logits = np.concatenate(out) if out else np.zeros((0, n_classes), dtype=np.float32)
    return logits.astype(np.float32), np.asarray(targets, dtype=np.int64)


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_temperature(logits: np.ndarray, targets: np.ndarray) -> float:
    """Temperature minimising NLL (LBFGS on log T), clamped to [0.05, 20]."""
    x = torch.as_tensor(np.asarray(logits), dtype=torch.float64)
    y = torch.as_tensor(np.asarray(targets), dtype=torch.long)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.5, max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(x / log_t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(min(max(log_t.exp().item(), 0.05), 20.0))


def ece(probs: np.ndarray, targets: np.ndarray, bins: int = 15) -> float:
    """Expected calibration error over equal-width bins of top-1 confidence in (0, 1]."""
    probs = np.asarray(probs)
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == np.asarray(targets)).astype(np.float64)
    idx = np.clip(np.ceil(conf * bins).astype(int) - 1, 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.sum() / len(conf) * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def choose_cutoff(
    probs: np.ndarray, targets: np.ndarray, unsupported_index: int, accept_precision: float
) -> float:
    """Smallest top-1 confidence t whose accepted set (not unsupported, conf >= t) is precise enough.

    Returns 1.0 when no t reaches `accept_precision`.
    """
    probs = np.asarray(probs)
    conf = probs.max(axis=1)
    top = probs.argmax(axis=1)
    right = top == np.asarray(targets)
    supported = top != unsupported_index
    for t in np.unique(conf):
        acc = supported & (conf >= t)
        if acc.any() and right[acc].mean() >= accept_precision:
            return float(t)
    return 1.0
