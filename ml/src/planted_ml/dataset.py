from collections import Counter
from collections.abc import Callable

import torch
from PIL import Image
from torch.utils.data import Dataset

from planted_ml.manifest import ManifestRow
from planted_ml.preprocess import load_rgb


class ManifestDataset(Dataset):
    def __init__(
        self,
        rows: list[ManifestRow],
        labels: list[str],
        transform: Callable[[Image.Image], torch.Tensor],
    ):
        index = {label: i for i, label in enumerate(labels)}
        for row in rows:
            if row.label not in index:
                raise ValueError(f"row {row.path} has label {row.label!r} not in labels")
        self.rows = rows
        self.labels = labels
        self.transform = transform
        self._index = index

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        row = self.rows[i]
        return self.transform(load_rgb(row.path)), self._index[row.label]


def class_weights(rows: list[ManifestRow], labels: list[str]) -> torch.Tensor:
    """1/sqrt(train count) per label, scaled to mean 1.0."""
    counts = Counter(r.label for r in rows if r.split == "train")
    for label in labels:
        if counts[label] == 0:
            raise ValueError(f"label {label!r} has no train rows")
    w = torch.tensor([counts[label] ** -0.5 for label in labels], dtype=torch.float32)
    return w / w.mean()
