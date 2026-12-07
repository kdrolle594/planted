import dataclasses
import tomllib
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class ModelConfig:
    name: str
    unsupported_label: str
    backbones: tuple[str, ...]
    test_roles: tuple[str, ...]
    input_size: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    epochs: int
    batch_size: int
    lr: float
    weight_decay: float
    seed: int
    min_images_per_class: int
    accept_precision: float
    max_model_mb: float
    gate_top3: float | None
    judge_min_photos: int


_TUPLE_KEYS = ("backbones", "test_roles", "mean", "std")


def load_config(path: Path) -> ModelConfig:
    with open(path, "rb") as f:
        data = tomllib.load(f)
    fields = {f.name for f in dataclasses.fields(ModelConfig)}
    unknown = sorted(set(data) - fields)
    if unknown:
        raise ValueError(f"unknown config key(s) in {path}: {', '.join(unknown)}")
    data.setdefault("gate_top3", None)
    for key in _TUPLE_KEYS:
        if key in data:
            data[key] = tuple(data[key])
    missing = sorted(fields - set(data))
    if missing:
        raise ValueError(f"missing config key(s) in {path}: {', '.join(missing)}")
    return ModelConfig(**data)
