import json
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

from planted_ml.config import REPO_ROOT, ModelConfig

FRUIT_UNSUPPORTED_KIND = "unsupported"
_ID_RE = re.compile(r"^[a-z0-9-]+__[a-z0-9_]+$")
_DISEASE_KINDS = ("disease", "healthy", "pest")


@dataclass(frozen=True)
class LabelInfo:
    label: str
    kind: str  # fruit: "stage" | disease: "disease" | "healthy" | "pest" | both: "unsupported"
    crop: str | None  # crop id; None for pests and unsupported
    part: str | None  # stage id (fruit) or condition (disease)
    ready_to_pick: bool | None  # fruit only


def _unsupported(label: str) -> LabelInfo:
    return LabelInfo(label, "unsupported", None, None, None)


def fruit_taxonomy(crops_dir: Path, unsupported_label: str) -> dict[str, LabelInfo]:
    out: dict[str, LabelInfo] = {}
    for path in sorted(Path(crops_dir).glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        crop = data.get("id", path.stem)
        for stage in data.get("fruitStages", []):
            label = f"{crop}__{stage['id']}"
            if label in out:
                raise ValueError(f"duplicate fruit label {label} (from {path})")
            out[label] = LabelInfo(label, "stage", crop, stage["id"], bool(stage["readyToPick"]))
    if unsupported_label in out:
        raise ValueError(f"fruit label {unsupported_label} collides with the unsupported label")
    out[unsupported_label] = _unsupported(unsupported_label)
    return out


def _parse_disease(entry: dict, path: Path) -> LabelInfo:
    lid = entry.get("id", "<no id>")
    unknown = sorted(set(entry) - {"id", "kind"})
    if unknown:
        raise ValueError(f"label {lid} in {path}: unknown key(s): {', '.join(unknown)}")
    missing = [k for k in ("id", "kind") if k not in entry]
    if missing:
        raise ValueError(f"label {lid} in {path}: missing key(s): {', '.join(missing)}")
    for key in ("id", "kind"):
        if not isinstance(entry[key], str):
            raise ValueError(f"label {lid} in {path}: {key} must be a string")
    kind = entry["kind"]
    if kind not in _DISEASE_KINDS:
        raise ValueError(f"label {lid} in {path}: kind must be one of {', '.join(_DISEASE_KINDS)}, got {kind!r}")
    if not _ID_RE.match(lid):
        raise ValueError(f"label {lid} in {path}: id must match {_ID_RE.pattern}")
    head, _, part = lid.partition("__")
    if (kind == "pest") != (head == "pest"):
        raise ValueError(f"label {lid} in {path}: kind 'pest' requires (and only allows) the pest__ prefix")
    if (kind == "healthy") != (part == "healthy"):
        raise ValueError(f"label {lid} in {path}: kind 'healthy' requires (and only allows) condition 'healthy'")
    crop = None if kind == "pest" else head
    return LabelInfo(lid, kind, crop, part, None)


def disease_taxonomy(labels_file: Path, unsupported_label: str) -> dict[str, LabelInfo]:
    with open(labels_file, "rb") as f:
        data = tomllib.load(f)
    unknown = sorted(set(data) - {"labels"})
    if unknown:
        raise ValueError(f"unknown key(s) in {labels_file}: {', '.join(unknown)}")
    out: dict[str, LabelInfo] = {}
    for entry in data.get("labels", []):
        if entry.get("id") == unsupported_label:
            raise ValueError(f"label {unsupported_label} in {labels_file}: the unsupported label is added automatically")
        info = _parse_disease(entry, labels_file)
        if info.label in out:
            raise ValueError(f"duplicate label id {info.label} in {labels_file}")
        out[info.label] = info
    out[unsupported_label] = _unsupported(unsupported_label)
    return out


def load_taxonomy(cfg: ModelConfig) -> dict[str, LabelInfo]:
    if cfg.name == "fruit":
        return fruit_taxonomy(REPO_ROOT / "content" / "crops", cfg.unsupported_label)
    if cfg.name == "disease":
        return disease_taxonomy(REPO_ROOT / "ml" / "configs" / "disease_labels.toml", cfg.unsupported_label)
    raise ValueError(f"unknown model name {cfg.name!r}")
