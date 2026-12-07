from pathlib import Path

import pytest

from planted_ml.adapters import Row, UnmappedClassError, folder_rows, load_mapping, tracker_rows
from planted_ml.sources import Source

HEADER = "photo_file,fruit_id,fruit_name,crop_id,stage_id,taken_on,picked_on,days_to_pick,width,height"


def _source(sid="plantdoc", role="field", mapping="m.toml"):
    return Source(
        id=sid,
        models=("disease",),
        url="https://example.com",
        license="CC",
        license_quote="q",
        checked_on="2026-12-01",
        ship_ok=True,
        role=role,
        fetch="manual",
        mapping=mapping,
    )


def _mapping(tmp_path, text):
    p = tmp_path / "m.toml"
    p.write_text(text, encoding="utf-8")
    return p


def test_folder_rows_maps_and_skips(tmp_path, make_image):
    raw = tmp_path / "raw" / "plantdoc"
    make_image(raw / "train" / "Tomato Early blight leaf" / "a.jpg")
    make_image(raw / "train" / "Tomato Early blight leaf" / "sub" / "b.JPG")
    make_image(raw / "test" / "Tomato healthy leaf" / "c.jpg")
    make_image(raw / "train" / "Tomato mites leaf" / "d.jpg")
    (raw / "train" / "Tomato Early blight leaf" / "notes.txt").write_text("x")
    m = _mapping(
        tmp_path,
        'roots = ["train", "test"]\n[classes]\n'
        '"Tomato Early blight leaf" = "tomato__early_blight"\n'
        '"Tomato healthy leaf" = "tomato__healthy"\n'
        '"Tomato mites leaf" = "skip"\n',
    )
    rows = folder_rows(raw, _source(), m)
    assert all(isinstance(r, Row) for r in rows)
    assert sorted(r.label for r in rows) == ["tomato__early_blight"] * 2 + ["tomato__healthy"]
    assert all(r.source == "plantdoc" and r.role == "field" for r in rows)
    assert all(Path(r.path).is_absolute() for r in rows)
    groups = {r.group for r in rows}
    assert len(groups) == 3
    assert "plantdoc:train/Tomato Early blight leaf/sub/b.JPG" in groups


def test_unmapped_folder_lists_all(tmp_path, make_image):
    raw = tmp_path / "raw" / "plantdoc"
    make_image(raw / "train" / "Zebra" / "a.jpg")
    make_image(raw / "train" / "Alpha" / "a.jpg")
    make_image(raw / "train" / "Known" / "a.jpg")
    m = _mapping(tmp_path, 'roots = ["train"]\n[classes]\n"Known" = "k"\n')
    with pytest.raises(UnmappedClassError) as e:
        folder_rows(raw, _source(), m)
    msg = str(e.value)
    assert "Zebra" in msg and "Alpha" in msg and "Known" not in msg
    assert msg.index("Alpha") < msg.index("Zebra")


def test_missing_root_raises(tmp_path):
    raw = tmp_path / "raw" / "plantdoc"
    raw.mkdir(parents=True)
    m = _mapping(tmp_path, 'roots = ["nope"]\n[classes]\n')
    with pytest.raises(ValueError, match="nope"):
        folder_rows(raw, _source(), m)


def test_load_mapping_strict(tmp_path):
    ok = _mapping(tmp_path, 'roots = ["a"]\n[classes]\n"X" = "y"\n')
    assert load_mapping(ok) == (["a"], {"X": "y"})
    for text in (
        'roots = ["a"]\nextra = 1\n[classes]\n',
        'roots = "a"\n[classes]\n',
        'roots = ["a"]\n[classes]\n"X" = 3\n',
        'roots = ["a"]\n',
    ):
        bad = tmp_path / "bad.toml"
        bad.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match="bad.toml"):
            load_mapping(bad)


def _export(root, name, lines, make_image, images=()):
    d = root / name
    d.mkdir(parents=True)
    (d / "labels.csv").write_bytes(("\r\n".join([HEADER, *lines]) + "\r\n").encode())
    for img in images:
        make_image(d / img)
    return d


def _line(photo, fruit, name, crop, stage):
    return f'{photo},{fruit},{name},{crop},{stage},2026-12-01,2026-12-09,8,300,200'


def test_tracker_rows_reads_export(tmp_path, make_image):
    _export(
        tmp_path,
        "planted-tracked-fruit-2026-12-10",
        [_line("photos/p1.jpg", "f1", '"papaya, by fence"', "papaya", "mature_green")],
        make_image,
        ["photos/p1.jpg"],
    )
    rows = tracker_rows(tmp_path, _source("tracker", "yard"))
    assert len(rows) == 1
    r = rows[0]
    assert (r.label, r.group, r.role, r.source) == ("papaya__mature_green", "tracker:f1", "yard", "tracker")
    assert Path(r.path).is_absolute() and Path(r.path).exists()


def test_tracker_later_export_wins(tmp_path, make_image):
    _export(
        tmp_path, "planted-tracked-fruit-2026-12-10",
        [_line("photos/p1.jpg", "f1", "x", "papaya", "full_size_green")], make_image, ["photos/p1.jpg"],
    )
    later = _export(
        tmp_path, "planted-tracked-fruit-2026-12-20",
        [_line("photos/p1.jpg", "f1", "x", "papaya", "mature_green")], make_image, ["photos/p1.jpg"],
    )
    rows = tracker_rows(tmp_path, _source("tracker", "yard"))
    assert [r.label for r in rows] == ["papaya__mature_green"]
    assert Path(rows[0].path) == (later / "photos" / "p1.jpg").resolve()


def test_tracker_falls_back_to_earlier_image(tmp_path, make_image):
    first = _export(
        tmp_path, "planted-tracked-fruit-2026-12-10",
        [_line("photos/p1.jpg", "f1", "x", "papaya", "full_size_green")], make_image, ["photos/p1.jpg"],
    )
    _export(
        tmp_path, "planted-tracked-fruit-2026-12-20",
        [_line("photos/p1.jpg", "f1", "x", "papaya", "mature_green")], make_image,
    )
    rows = tracker_rows(tmp_path, _source("tracker", "yard"))
    assert rows[0].label == "papaya__mature_green"
    assert Path(rows[0].path) == (first / "photos" / "p1.jpg").resolve()


def test_tracker_missing_image_is_skipped(tmp_path, make_image):
    _export(
        tmp_path, "planted-tracked-fruit-2026-12-10",
        [
            _line("photos/gone.jpg", "f1", "x", "papaya", "mature_green"),
            _line("photos/here.jpg", "f2", "x", "papaya", "mature_green"),
        ],
        make_image, ["photos/here.jpg"],
    )
    rows = tracker_rows(tmp_path, _source("tracker", "yard"))
    assert [r.group for r in rows] == ["tracker:f2"]
