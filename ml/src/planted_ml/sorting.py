"""Hand-sorting photos from mixed dataset folders (mapping value "sort").

A folder whose photos cover more than one of our stages maps to "sort". Its photos only
reach the manifest once someone gives each one a label in a sorted-labels CSV:
ml/sources/sorted/<source-id>.csv with columns number,file,sha1,label. Photos are keyed by
the sha1 of the file, so the CSV keeps working wherever the raw data lives. A blank label
means "not sorted yet"; "skip" leaves the photo out on purpose.

The same contact-sheet drawing also makes sample sheets: a few random manifest photos per
source and label, for checking by eye that a source's photos match its role and labels.
"""

import csv
import math
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

SORT_COLUMNS = ("number", "file", "sha1", "label")
_TILE = 220
_COLS = 6
_ROWS = 6
_TITLE = 28  # height of the title band on sample sheets


def load_sorted(sorted_dir: Path) -> dict[str, str]:
    """sha1 -> label from every CSV in sorted_dir (blank labels ignored)."""
    out: dict[str, str] = {}
    where: dict[str, str] = {}
    sorted_dir = Path(sorted_dir)
    if not sorted_dir.is_dir():
        return out
    for path in sorted(sorted_dir.glob("*.csv")):
        for sha, label in load_sorted_file(path).items():
            if sha in out and out[sha] != label:
                raise ValueError(
                    f"photo {sha} has two labels: {out[sha]!r} ({where[sha]}) and {label!r} ({path})"
                )
            out[sha], where[sha] = label, str(path)
    return out


def load_sorted_file(path: Path) -> dict[str, str]:
    """sha1 -> label from one sorted-labels CSV (blank labels ignored)."""
    out: dict[str, str] = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != SORT_COLUMNS:
            raise ValueError(f"{path}: header must be {','.join(SORT_COLUMNS)}, got {reader.fieldnames}")
        for rec in reader:
            sha, label = (rec["sha1"] or "").strip(), (rec["label"] or "").strip()
            if not sha or not label:
                continue
            if sha in out and out[sha] != label:
                raise ValueError(f"{path}: photo {sha} has two labels: {out[sha]!r} and {label!r}")
            out[sha] = label
    return out


def write_sort_sheet(
    photos: list[tuple[str, Path, str]], known: dict[str, str], out_dir: Path, name: str
) -> tuple[Path, list[Path]]:
    """Write <name>.csv (numbered, labels already known filled in) and numbered contact sheets.

    photos: (file as shown in the CSV, image path, sha1), in the order to number them.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{name}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(SORT_COLUMNS)
        for i, (shown, _, sha) in enumerate(photos, start=1):
            w.writerow([i, shown, sha, known.get(sha, "")])

    tiles = []
    for i, (_, path, sha) in enumerate(photos, start=1):
        done = known.get(sha, "")
        tiles.append((path, f"#{i}" + (f"  {done}" if done else "")))
    return csv_path, draw_sheets(tiles, out_dir, name)


def draw_sheets(
    tiles: list[tuple[Path, str]], out_dir: Path, name: str, title: str | None = None
) -> list[Path]:
    """Contact sheets of 36 photos (6 x 6), each with its caption above it.

    tiles: (image path, caption), in order. Writes <name>-sheet-001.jpg, -002.jpg, ... into
    out_dir and returns their paths. With a title, each sheet gets it in a band across the top.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    top = _TITLE if title else 0
    sheets = []
    per = _COLS * _ROWS
    for s in range(math.ceil(len(tiles) / per)):
        chunk = tiles[s * per:(s + 1) * per]
        rows = math.ceil(len(chunk) / _COLS)
        sheet = Image.new("RGB", (_COLS * _TILE, top + rows * (_TILE + 20)), "white")
        draw = ImageDraw.Draw(sheet)
        if title:
            draw.text((4, 8), title, fill="black")
        for j, (path, caption) in enumerate(chunk):
            x, y = (j % _COLS) * _TILE, top + (j // _COLS) * (_TILE + 20)
            try:
                with Image.open(path) as img:
                    img = ImageOps.exif_transpose(img).convert("RGB")
                    img.thumbnail((_TILE - 8, _TILE - 8))
                    sheet.paste(img, (x + 4, y + 20))
            except Exception:
                draw.text((x + 4, y + 40), "unreadable", fill="red")
            draw.text((x + 4, y + 4), caption, fill="black")
        sheet_path = out_dir / f"{name}-sheet-{s + 1:03d}.jpg"
        sheet.save(sheet_path, "JPEG", quality=85)
        sheets.append(sheet_path)
    return sheets


def pick_samples(rows: list, per: int = 12, seed: int = 0) -> dict[tuple[str, str, str], list]:
    """Up to `per` random manifest rows for each (source, role, label), in key order.

    The same rows and seed always give the same picks, whatever order the rows come in.
    """
    if per < 1:
        raise ValueError(f"--per must be at least 1, got {per}")
    groups: dict[tuple[str, str, str], list] = {}
    for row in rows:
        groups.setdefault((row.source, row.role, row.label), []).append(row)
    rng = random.Random(seed)
    out = {}
    for key in sorted(groups):
        group = sorted(groups[key], key=lambda r: r.path)
        out[key] = sorted(rng.sample(group, min(per, len(group))), key=lambda r: r.path)
    return out


def write_sample_sheets(rows: list, out_dir: Path, per: int = 12, seed: int = 0) -> list[Path]:
    """One titled contact sheet per (source, label): `per` random photos from the manifest.

    Sheets are named <source>__<label>-sheet-001.jpg; each tile's caption is its split.
    """
    sheets = []
    for (source, role, label), picks in pick_samples(rows, per, seed).items():
        total = sum(1 for r in rows if (r.source, r.label) == (source, label))
        title = f"source: {source}   role: {role}   label: {label}   ({len(picks)} of {total} photos)"
        tiles = [(Path(r.path), r.split) for r in picks]
        sheets += draw_sheets(tiles, out_dir, f"{source}__{label}", title=title)
    return sheets
