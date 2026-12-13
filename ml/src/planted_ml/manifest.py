"""Build the training manifest: readable images, known labels, no duplicates, leak-proof splits."""

import csv
import dataclasses
import hashlib
import io
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from PIL import Image, ImageOps

from planted_ml.adapters import SKIP, SORT, Row, folder_rows, mapping_format, tracker_rows, voc_rows
from planted_ml.config import REPO_ROOT, ModelConfig
from planted_ml.sources import Source
from planted_ml.taxonomy import LabelInfo

Split = Literal["train", "val", "test"]
MIN_SIDE = 64
_ROLE_ORDER = ("yard", "field", "negative", "lab")
_COLUMNS = ("path", "label", "source", "role", "group", "split", "sha1")
_MAX_EXAMPLES = 20


@dataclass(frozen=True)
class ManifestRow:
    path: str
    label: str
    source: str
    role: str
    group: str
    split: Split
    sha1: str


@dataclass
class BuildReport:
    kept: int
    dropped: list[tuple[str, str]] = field(default_factory=list)  # (path, reason)
    below_minimum: dict[str, int] = field(default_factory=dict)  # label -> train rows it had

    def to_markdown(self) -> str:
        lines = [
            "# Manifest report",
            "",
            f"Kept {self.kept} images and dropped {len(self.dropped)}.",
            "",
        ]
        groups: dict[str, list[str]] = defaultdict(list)
        for path, reason in self.dropped:
            key = "duplicate" if reason.startswith("duplicate of ") else reason
            if reason.startswith("class below minimum"):
                key = "class below minimum"
            elif reason.startswith("label not in taxonomy: "):
                key = reason
            groups[key].append(path)
        if groups:
            lines += ["## Dropped images", "", "| Reason | Count | Examples |", "|---|---|---|"]
            for reason, paths in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
                shown = "<br>".join(paths[:_MAX_EXAMPLES])
                more = f"<br>... and {len(paths) - _MAX_EXAMPLES} more" if len(paths) > _MAX_EXAMPLES else ""
                lines.append(f"| {reason} | {len(paths)} | {shown}{more} |")
            lines.append("")
        if self.below_minimum:
            lines += ["## Not in the model yet", "", "| Label | Training images |", "|---|---|"]
            for label, n in sorted(self.below_minimum.items()):
                lines.append(f"| {label} | {n} |")
            lines.append("")
        return "\n".join(lines)


def split_for(role: str, group: str, cfg: ModelConfig) -> Split:
    h = int(hashlib.sha1(f"{cfg.seed}:{group}".encode()).hexdigest()[:8], 16) % 100
    if role in cfg.test_roles:
        t, v = (50, 60) if role == "yard" else (15, 30)
        return "test" if h < t else "val" if h < v else "train"
    return "val" if h < 10 else "train"


def _inspect(path: str) -> tuple[str | None, str | None]:
    """Return (sha1, None) if the image is usable, else (None, reason)."""
    try:
        data = Path(path).read_bytes()
        with Image.open(io.BytesIO(data)) as img:
            img = ImageOps.exif_transpose(img)
            img.load()
            if min(img.size) < MIN_SIDE:
                return None, "too small"
    except Exception:
        return None, "unreadable"
    return hashlib.sha1(data).hexdigest(), None


def _priority(role: str) -> int:
    return _ROLE_ORDER.index(role) if role in _ROLE_ORDER else len(_ROLE_ORDER)


def build_manifest(
    rows: list[Row],
    taxonomy: dict[str, LabelInfo],
    cfg: ModelConfig,
    sorted_labels: dict[str, str] | None = None,
    source_crops: dict[str, set[str]] | None = None,
) -> tuple[list[ManifestRow], BuildReport]:
    """sorted_labels: sha1 -> hand label for rows whose mapping said "sort" (see sorting.py).

    source_crops: source id -> crop ids its mapping already uses. A hand label for any other
    crop (a banana photo typed as tomato__red) is dropped rather than trusted.
    """
    sorted_labels = sorted_labels or {}
    source_crops = source_crops or {}
    dropped: list[tuple[str, str]] = []
    survivors: list[tuple[Row, str]] = []
    for row in rows:
        sha, reason = _inspect(row.path)
        if not reason and row.label == SORT:
            hand = sorted_labels.get(sha)
            if not hand:
                reason = "not sorted yet"
            elif hand == SKIP:
                reason = "sorted as skip"
            elif row.source in source_crops and hand.split("__", 1)[0] not in source_crops[row.source]:
                reason = f"hand label crop not in source: {hand}"
            else:
                row = dataclasses.replace(row, label=hand)
        if reason:
            dropped.append((row.path, reason))
        elif row.label not in taxonomy:
            dropped.append((row.path, f"label not in taxonomy: {row.label}"))
        else:
            survivors.append((row, sha))

    by_sha: dict[str, list[Row]] = defaultdict(list)
    for row, sha in survivors:
        by_sha[sha].append(row)
    winner = {sha: min(rs, key=lambda r: (_priority(r.role), r.path)) for sha, rs in by_sha.items()}

    kept: list[ManifestRow] = []
    for row, sha in survivors:
        w = winner[sha]
        if row is not w:
            dropped.append((row.path, f"duplicate of {w.path}"))
            continue
        kept.append(ManifestRow(row.path, row.label, row.source, row.role, row.group,
                                split_for(row.role, row.group, cfg), sha))

    train_counts = Counter(r.label for r in kept if r.split == "train")
    small = {l for l in {r.label for r in kept} if train_counts[l] < cfg.min_images_per_class}
    below = {l: train_counts[l] for l in sorted(small)}
    final = []
    for r in kept:
        if r.label in small:
            dropped.append((r.path, f"class below minimum ({below[r.label]})"))
        else:
            final.append(r)
    return final, BuildReport(kept=len(final), dropped=dropped, below_minimum=below)


def write_manifest(rows: list[ManifestRow], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(_COLUMNS)
        for r in rows:
            w.writerow([r.path, r.label, r.source, r.role, r.group, r.split, r.sha1])


def read_manifest(path: Path) -> list[ManifestRow]:
    with open(path, newline="", encoding="utf-8") as f:
        return [ManifestRow(**rec) for rec in csv.DictReader(f)]


def labels_in(rows: list[ManifestRow]) -> list[str]:
    return sorted({r.label for r in rows})


def collect_rows(
    cfg: ModelConfig,
    sources: dict[str, Source],
    raw_dir: Path,
    mappings_dir: Path | None = None,
) -> list[Row]:
    mappings_dir = mappings_dir or REPO_ROOT / "ml/sources/mappings"
    rows: list[Row] = []
    for sid, src in sources.items():
        if src.mapping is None and src.role != "yard":
            raise ValueError(f"source {sid} has no mapping and role {src.role!r}; only yard sources use tracker exports")
        folder = Path(raw_dir) / sid
        if not folder.is_dir():
            print(f"skipping {sid}: no raw folder at {folder}")
            continue
        if src.mapping is not None:
            mapping = mappings_dir / src.mapping
            reader = voc_rows if mapping_format(mapping) == "voc" else folder_rows
            rows += reader(folder, src, mapping)
        else:
            rows += tracker_rows(folder, src)
    return rows
