"""Turn raw datasets and Fruit tracker exports into uniform Row records."""

import csv
import hashlib
import os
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


_FORMATS = ("folders", "voc")
_DEFAULT_PAD = 0.25


def _read_mapping(path: Path) -> dict:
    with open(path, "rb") as f:
        data = tomllib.load(f)
    extra = sorted(set(data) - {"roots", "classes", "format", "pad"})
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
    fmt = data.get("format", "folders")
    if fmt not in _FORMATS:
        raise ValueError(f"format must be one of {', '.join(_FORMATS)} in {path}, got {fmt!r}")
    if "pad" in data:
        pad = data["pad"]
        if fmt != "voc":
            raise ValueError(f"pad is only for format = \"voc\" in {path}")
        if isinstance(pad, bool) or not isinstance(pad, (int, float)) or not 0 <= pad <= 2:
            raise ValueError(f"pad must be a number from 0 to 2 in {path}")
    return data


def load_mapping(path: Path) -> tuple[list[str], dict[str, str]]:
    data = _read_mapping(path)
    return list(data["roots"]), dict(data["classes"])


def mapping_crops(path: Path) -> set[str]:
    """Crop ids the mapping's labels name (e.g. {"banana"}); skip, sort and negatives add none."""
    return {label.split("__", 1)[0] for label in load_mapping(path)[1].values() if "__" in label}


def mapping_format(path: Path) -> str:
    """"folders" (one folder per class) or "voc" (Pascal VOC boxes, one crop per object)."""
    return _read_mapping(path).get("format", "folders")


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


def _crop_box(size: tuple[int, int], box: tuple[int, int, int, int], pad: float) -> tuple[int, int, int, int]:
    """A square around the box, padded on each side, shifted (then clipped) to fit the photo."""
    w, h = size
    x0, y0, x1, y1 = box
    side = round(max(x1 - x0, y1 - y0) * (1 + 2 * pad))
    side = max(1, min(side, w, h))
    left = round((x0 + x1) / 2 - side / 2)
    top = round((y0 + y1) / 2 - side / 2)
    left = min(max(left, 0), w - side)
    top = min(max(top, 0), h - side)
    return left, top, left + side, top + side


def _clamp_box(box: tuple[float, float, float, float], size: tuple[int, int]) -> tuple[int, int, int, int] | None:
    """Whole-pixel box clipped to the photo, or None when nothing of it is left."""
    w, h = size
    x0, y0, x1, y1 = (round(v) for v in box)
    x0, x1 = max(0, min(x0, w)), max(0, min(x1, w))
    y0, y1 = max(0, min(y0, h)), max(0, min(y1, h))
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None


def _voc_image(images_dir: Path, filename: str, xml_path: Path) -> Path:
    """The photo an annotation names, refused unless it is a plain path inside JPEGImages/."""
    parts = filename.replace("\\", "/").split("/")
    if (not filename or filename.startswith("/") or ":" in filename or ".." in parts
            or Path(filename).is_absolute()):
        raise ValueError(f"{xml_path}: filename {filename!r} must be a plain path inside JPEGImages/")
    image = (images_dir / filename).resolve()
    if not image.is_relative_to(images_dir.resolve()):
        raise ValueError(f"{xml_path}: filename {filename!r} points outside JPEGImages/")
    return image


def _parse_voc(xml_path: Path):
    """Parse one annotation file (no DTDs or entities: the data is downloaded, so untrusted)."""
    import defusedxml.ElementTree as DET
    from defusedxml import DefusedXmlException

    try:
        root = DET.parse(xml_path, forbid_dtd=True)
        root = root.getroot()
    except (DefusedXmlException, DET.ParseError) as err:
        raise ValueError(f"{xml_path}: refused or unreadable annotation XML ({err})") from err
    objects = []
    for obj in root.iter("object"):
        name = (obj.findtext("name") or "").strip()
        b = obj.find("bndbox")
        try:
            box = tuple(float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        except (AttributeError, TypeError, ValueError) as err:
            raise ValueError(f"{xml_path}: object {name!r} has a missing or non-numeric box") from err
        objects.append((name, box))
    return (root.findtext("filename") or "").strip() or f"{xml_path.stem}.jpg", objects


def voc_rows(raw_dir: Path, source: Source, mapping_path: Path) -> list[Row]:
    """Rows for a box-annotated source: each root holds Annotations/*.xml and JPEGImages/.

    Every object whose name maps to a label is cut out as a padded square crop, written once
    under <raw_dir>/.crops/pad-<pad>/ and reused after that. The file name carries a hash of
    the crop window, so editing a box or the pad writes a fresh crop instead of reusing a stale
    one. All crops of one photo share its group, so
    they land in the same split. Boxes are clipped to the photo; empty boxes are skipped.
    """
    from PIL import Image

    data = _read_mapping(mapping_path)
    roots, classes = data["roots"], data["classes"]
    pad = float(data.get("pad", _DEFAULT_PAD))
    raw_dir = Path(raw_dir).resolve()
    crops_dir = raw_dir / ".crops" / f"pad-{pad:g}"
    found: list[tuple[Path, list[tuple[str, tuple[float, float, float, float]]]]] = []
    names: set[str] = set()
    for root in roots:
        ann_dir = raw_dir / root / "Annotations"
        if not ann_dir.is_dir():
            raise ValueError(f"root {root!r} listed in {mapping_path} has no Annotations/ under {raw_dir}")
        for xml_path in sorted(ann_dir.glob("*.xml")):
            filename, objects = _parse_voc(xml_path)
            image = _voc_image(raw_dir / root / "JPEGImages", filename, xml_path)
            names.update(n for n, _ in objects)
            found.append((image, objects))

    unmapped = sorted(n for n in names if n not in classes)
    if unmapped:
        raise UnmappedClassError(
            f"{len(unmapped)} object name(s) in {source.id} not in {mapping_path}: " + ", ".join(unmapped)
        )

    rows: list[Row] = []
    for image, objects in found:
        wanted = [(i, classes[n], box) for i, (n, box) in enumerate(objects) if classes[n] != SKIP]
        if not wanted or not image.is_file():
            continue
        rel = image.relative_to(raw_dir).as_posix()
        out_dir = crops_dir / Path(rel).parent
        with Image.open(image) as img:
            size = img.size
            kept = []
            for i, label, raw in wanted:
                b = _clamp_box(raw, size)
                if b is not None:
                    crop = _crop_box(size, b, pad)
                    kept.append((i, label, crop, out_dir / _crop_name(image.stem, i, crop)))
            todo = [(crop, path) for _, _, crop, path in kept if not path.is_file()]
            if todo:
                out_dir.mkdir(parents=True, exist_ok=True)
                rgb = img.convert("RGB")
                for crop, path in todo:
                    tmp = path.with_name(path.name + ".writing")
                    rgb.crop(crop).save(tmp, "JPEG", quality=95)
                    os.replace(tmp, path)  # a disconnect mid-write never leaves a truncated crop
        for i, label, _, path in kept:
            rows.append(Row(str(path), label, source.id, source.role, f"{source.id}:{rel}"))
    return rows


def _crop_name(stem: str, index: int, crop: tuple[int, int, int, int]) -> str:
    """The crop's file name carries a hash of its pixel window, so a changed box or pad makes a new file."""
    tag = hashlib.sha1(",".join(map(str, crop)).encode()).hexdigest()[:8]
    return f"{stem}__{index}-{tag}.jpg"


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
