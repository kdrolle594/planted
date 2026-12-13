"""Hand-sorting photos from mixed dataset folders (mapping value "sort").

A folder whose photos cover more than one of our stages maps to "sort". Its photos only
reach the manifest once someone gives each one a label in a sorted-labels CSV:
ml/sources/sorted/<source-id>.csv with columns number,file,sha1,label. Photos are keyed by
the sha1 of the file, so the CSV keeps working wherever the raw data lives. A blank label
means "not sorted yet"; "skip" leaves the photo out on purpose.
"""

import csv
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

SORT_COLUMNS = ("number", "file", "sha1", "label")
_TILE = 220
_COLS = 6
_ROWS = 6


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

    sheets = []
    per = _COLS * _ROWS
    for s in range(math.ceil(len(photos) / per)):
        chunk = photos[s * per:(s + 1) * per]
        rows = math.ceil(len(chunk) / _COLS)
        sheet = Image.new("RGB", (_COLS * _TILE, rows * (_TILE + 20)), "white")
        draw = ImageDraw.Draw(sheet)
        for j, (_, path, sha) in enumerate(chunk):
            number = s * per + j + 1
            x, y = (j % _COLS) * _TILE, (j // _COLS) * (_TILE + 20)
            try:
                with Image.open(path) as img:
                    img = ImageOps.exif_transpose(img).convert("RGB")
                    img.thumbnail((_TILE - 8, _TILE - 8))
                    sheet.paste(img, (x + 4, y + 20))
            except Exception:
                draw.text((x + 4, y + 40), "unreadable", fill="red")
            done = known.get(sha, "")
            draw.text((x + 4, y + 4), f"#{number}" + (f"  {done}" if done else ""), fill="black")
        sheet_path = out_dir / f"{name}-sheet-{s + 1:03d}.jpg"
        sheet.save(sheet_path, "JPEG", quality=85)
        sheets.append(sheet_path)
    return csv_path, sheets
