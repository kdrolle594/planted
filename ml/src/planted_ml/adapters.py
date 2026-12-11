"""Turn raw datasets and Fruit tracker exports into uniform Row records."""

import csv
import tomllib
from dataclasses import dataclass
from pathlib import Path

from planted_ml.sources import Source

SKIP = "skip"
SORT = "sort"  # mixed folder: each photo gets a hand label (planted_ml.sorting)
_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
_TRACKER_COLUMNS = (
    "photo_file", "fruit_id", "fruit_name", "crop_id", "stage_id",
    "taken_on", "picked_on", "days_to_pick", "width", "height",
)


@dataclass(frozen=True)
class Row:
    path: str  # absolute path to the image
    label: str
    source: str  # Source.id
    role: str  # Source.role
    group: str  # photos that must share a split


class UnmappedClassError(Exception):
    pass


def load_mapping(path: Path) -> tuple[list[str], dict[str, str]]:
    with open(path, "rb") as f:
        data = tomllib.load(f)
    extra = sorted(set(data) - {"roots", "classes"})
    if extra:
        raise ValueError(f"unknown key(s) in {path}: {', '.join(extra)}")
    for key in ("roots", "classes"):
        if key not in data:
            raise ValueError(f"missing key {key} in {path}")
    roots, classes = data["roots"], data["classes"]
    if not isinstance(roots, list) or not all(isinstance(r, str) for r in roots):
        raise ValueError(f"roots must be a list of strings in {path}")
    if not isinstance(classes, dict) or not all(isinstance(v, str) for v in classes.values()):
        raise ValueError(f"classes must be a table of strings in {path}")
    return list(roots), dict(classes)


def folder_rows(raw_dir: Path, source: Source, mapping_path: Path) -> list[Row]:
    roots, classes = load_mapping(mapping_path)
    raw_dir = Path(raw_dir).resolve()
    found: list[tuple[Path, str]] = []  # (class folder, class name)
    for root in roots:
        root_dir = raw_dir / root
        if not root_dir.is_dir():
            raise ValueError(f"root {root!r} listed in {mapping_path} does not exist under {raw_dir}")
        found.extend((d, d.name) for d in sorted(root_dir.iterdir()) if d.is_dir())

    unmapped = sorted({name for _, name in found if name not in classes})
    if unmapped:
        raise UnmappedClassError(
            f"{len(unmapped)} class folder(s) in {source.id} not in {mapping_path}: "
            + ", ".join(unmapped)
        )

    rows: list[Row] = []
    for folder, name in found:
        label = classes[name]
        if label == SKIP:
            continue
        for img in sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in _IMAGE_EXTS):
            rel = img.relative_to(raw_dir).as_posix()
            rows.append(Row(str(img), label, source.id, source.role, f"{source.id}:{rel}"))
    return rows


def tracker_rows(export_dir: Path, source: Source) -> list[Row]:
    export_dir = Path(export_dir)
    # photo_file -> (fruit_id, label, image path or None); later exports override
    merged: dict[str, tuple[str, str, Path | None]] = {}
    for csv_path in sorted(export_dir.glob("*/labels.csv"), key=lambda p: p.parent.name):
        with open(csv_path, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            if tuple(reader.fieldnames or ()) != _TRACKER_COLUMNS:
                raise ValueError(f"unexpected header in {csv_path}: {reader.fieldnames}")
            for rec in reader:
                photo = rec["photo_file"]
                img = (csv_path.parent / photo).resolve()
                prev = merged.get(photo)
                path = img if img.is_file() else (prev[2] if prev else None)
                merged[photo] = (rec["fruit_id"], f"{rec['crop_id']}__{rec['stage_id']}", path)
    return [
        Row(str(path), label, source.id, source.role, f"tracker:{fruit_id}")
        for fruit_id, label, path in merged.values()
        if path is not None
    ]
