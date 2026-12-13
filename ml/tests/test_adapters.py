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


# ---- box-annotated (Pascal VOC) sources: one crop per labelled fruit ----

from planted_ml.adapters import mapping_format, voc_rows  # noqa: E402


def _voc(root, stem, size, objects):
    """Write root/JPEGImages/<stem>.jpg (each box filled with its own colour) and its XML."""
    from PIL import Image, ImageDraw

    (root / "JPEGImages").mkdir(parents=True, exist_ok=True)
    (root / "Annotations").mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, (20, 120, 20))
    draw = ImageDraw.Draw(img)
    parts = []
    for i, (name, (x0, y0, x1, y1)) in enumerate(objects):
        if x1 > x0 and y1 > y0:
            draw.rectangle([x0, y0, x1 - 1, y1 - 1], fill=(200, 30 + 40 * i, 30))
        parts.append(f"<object><name>{name}</name><bndbox><xmin>{x0}</xmin><ymin>{y0}</ymin>"
                     f"<xmax>{x1}</xmax><ymax>{y1}</ymax></bndbox></object>")
    img.save(root / "JPEGImages" / f"{stem}.jpg", "JPEG", quality=95)
    (root / "Annotations" / f"{stem}.xml").write_text(
        f"<annotation><filename>{stem}.jpg</filename>{''.join(parts)}</annotation>", encoding="utf-8")


def _voc_mapping(tmp_path, classes, extra=""):
    body = "".join(f'"{k}" = "{v}"\n' for k, v in classes.items())
    return _mapping(tmp_path, f'format = "voc"\nroots = ["set"]\n{extra}[classes]\n{body}')


def test_voc_rows_crop_each_mapped_box_and_share_the_photo_group(tmp_path):
    from PIL import Image

    raw = tmp_path / "raw" / "agrob"
    _voc(raw / "set", "f1", (400, 300), [("breaking", (100, 100, 180, 180)), ("unriped", (300, 50, 340, 90)),
                                          ("riped", (10, 200, 90, 280))])
    m = _voc_mapping(tmp_path, {"breaking": "tomato__breaker", "riped": "tomato__red", "unriped": "skip"})
    assert mapping_format(m) == "voc"
    rows = voc_rows(raw, _source("agrob", mapping="m.toml"), m)
    assert sorted(r.label for r in rows) == ["tomato__breaker", "tomato__red"]
    assert {r.group for r in rows} == {"agrob:set/JPEGImages/f1.jpg"}
    assert all(r.source == "agrob" and r.role == "field" for r in rows)
    breaker = next(r for r in rows if r.label == "tomato__breaker")
    with Image.open(breaker.path) as crop:
        assert crop.size == (120, 120)  # 80 px box + 25% padding each side, square
        assert crop.getpixel((60, 60))[0] > 150  # centred on the fruit
    assert Path(breaker.path).resolve().is_relative_to(raw.resolve())
    # a second call reuses the crops it already wrote
    again = voc_rows(raw, _source("agrob", mapping="m.toml"), m)
    assert sorted(r.path for r in again) == sorted(r.path for r in rows)


def test_voc_changing_pad_rebuilds_the_crops(tmp_path):
    from PIL import Image

    raw = tmp_path / "raw" / "agrob"
    _voc(raw / "set", "f1", (400, 300), [("riped", (100, 100, 180, 180))])
    m = _voc_mapping(tmp_path, {"riped": "tomato__red"}, extra="pad = 0.25\n")
    (first,) = voc_rows(raw, _source("agrob", mapping="m.toml"), m)
    m = _voc_mapping(tmp_path, {"riped": "tomato__red"}, extra="pad = 0.5\n")
    (second,) = voc_rows(raw, _source("agrob", mapping="m.toml"), m)
    with Image.open(first.path) as a, Image.open(second.path) as b:
        assert (a.size, b.size) == ((120, 120), (160, 160))


def test_voc_changing_a_box_rebuilds_its_crop(tmp_path):
    from PIL import Image

    raw = tmp_path / "raw" / "agrob"
    _voc(raw / "set", "f1", (400, 300), [("riped", (100, 100, 180, 180))])
    m = _voc_mapping(tmp_path, {"riped": "tomato__red"}, extra="pad = 0\n")
    voc_rows(raw, _source("agrob", mapping="m.toml"), m)
    _voc(raw / "set", "f1", (400, 300), [("riped", (100, 100, 140, 140))])
    (row,) = voc_rows(raw, _source("agrob", mapping="m.toml"), m)
    with Image.open(row.path) as crop:
        assert crop.size == (40, 40)


def test_voc_a_leftover_temp_crop_is_not_used(tmp_path):
    from PIL import Image

    raw = tmp_path / "raw" / "agrob"
    _voc(raw / "set", "f1", (400, 300), [("riped", (100, 100, 180, 180))])
    m = _voc_mapping(tmp_path, {"riped": "tomato__red"})
    (row,) = voc_rows(raw, _source("agrob", mapping="m.toml"), m)
    final = Path(row.path)
    final.unlink()
    leftovers = [final.with_name(final.name + suffix) for suffix in (".tmp", ".writing")]
    for p in leftovers:
        p.write_bytes(b"\xff\xd8 truncated")  # what a disconnect mid-write leaves
    (again,) = voc_rows(raw, _source("agrob", mapping="m.toml"), m)
    assert Path(again.path) == final
    with Image.open(final) as crop:
        crop.load()
        assert crop.size == (120, 120)
    assert not list(final.parent.glob("*.writing"))


def test_voc_crop_is_kept_inside_the_photo(tmp_path):
    from PIL import Image

    raw = tmp_path / "raw" / "agrob"
    _voc(raw / "set", "edge", (200, 150), [("riped", (0, 0, 60, 40))])
    m = _voc_mapping(tmp_path, {"riped": "tomato__red"}, extra="pad = 0.5\n")
    (row,) = voc_rows(raw, _source("agrob", mapping="m.toml"), m)
    with Image.open(row.path) as crop:
        assert crop.size == (120, 120)  # side = 60 * (1 + 2 * 0.5), shifted to fit at the corner


def test_voc_unmapped_object_names_are_listed(tmp_path):
    raw = tmp_path / "raw" / "agrob"
    _voc(raw / "set", "f1", (200, 200), [("zebra", (10, 10, 50, 50)), ("alpha", (60, 60, 90, 90))])
    m = _voc_mapping(tmp_path, {"riped": "tomato__red"})
    with pytest.raises(UnmappedClassError, match="alpha.*zebra"):
        voc_rows(raw, _source("agrob", mapping="m.toml"), m)


def test_mapping_format_checks(tmp_path):
    plain = _mapping(tmp_path, 'roots = ["a"]\n[classes]\n"X" = "y"\n')
    assert mapping_format(plain) == "folders"
    bad = _mapping(tmp_path, 'format = "coco"\nroots = ["a"]\n[classes]\n')
    with pytest.raises(ValueError, match="coco"):
        load_mapping(bad)
    pad_on_folders = _mapping(tmp_path, 'pad = 0.2\nroots = ["a"]\n[classes]\n')
    with pytest.raises(ValueError, match="pad"):
        load_mapping(pad_on_folders)


def test_voc_xml_with_a_doctype_or_entity_is_refused(tmp_path):
    raw = tmp_path / "raw" / "agrob"
    _voc(raw / "set", "f1", (200, 200), [("riped", (10, 10, 90, 90))])
    xml = raw / "set" / "Annotations" / "f1.xml"
    xml.write_text('<?xml version="1.0"?><!DOCTYPE a [<!ENTITY e "riped">]>'
                   "<annotation><filename>f1.jpg</filename><object><name>&e;</name><bndbox>"
                   "<xmin>10</xmin><ymin>10</ymin><xmax>90</xmax><ymax>90</ymax></bndbox></object>"
                   "</annotation>", encoding="utf-8")
    m = _voc_mapping(tmp_path, {"riped": "tomato__red"})
    with pytest.raises(ValueError, match="f1.xml"):
        voc_rows(raw, _source("agrob", mapping="m.toml"), m)


@pytest.mark.parametrize("filename", ["../x.jpg", "sub/../../x.jpg", "/etc/x.jpg", "C:/x.jpg"])
def test_voc_filename_outside_jpegimages_is_refused(tmp_path, filename):
    raw = tmp_path / "raw" / "agrob"
    _voc(raw / "set", "f1", (200, 200), [("riped", (10, 10, 90, 90))])
    xml = raw / "set" / "Annotations" / "f1.xml"
    xml.write_text(xml.read_text(encoding="utf-8").replace("<filename>f1.jpg</filename>",
                                                          f"<filename>{filename}</filename>"), encoding="utf-8")
    m = _voc_mapping(tmp_path, {"riped": "tomato__red"})
    with pytest.raises(ValueError, match="filename"):
        voc_rows(raw, _source("agrob", mapping="m.toml"), m)


def test_voc_boxes_are_clamped_to_the_photo_and_empty_boxes_skipped(tmp_path):
    from PIL import Image

    raw = tmp_path / "raw" / "agrob"
    _voc(raw / "set", "f1", (200, 150), [("riped", (150, 100, 260, 210)),  # runs off the photo
                                          ("riped", (50, 50, 50, 80)),       # zero width
                                          ("riped", (90, 90, 60, 120)),      # negative width
                                          ("riped", (-80, -80, -10, -10))])  # wholly outside
    m = _voc_mapping(tmp_path, {"riped": "tomato__red"}, extra="pad = 0\n")
    rows = voc_rows(raw, _source("agrob", mapping="m.toml"), m)
    assert len(rows) == 1
    with Image.open(rows[0].path) as crop:
        assert crop.size == (50, 50)  # clamped box is 50 x 50 (150..200, 100..150)


def test_voc_non_numeric_box_is_refused(tmp_path):
    raw = tmp_path / "raw" / "agrob"
    _voc(raw / "set", "f1", (200, 200), [("riped", (10, 10, 90, 90))])
    xml = raw / "set" / "Annotations" / "f1.xml"
    xml.write_text(xml.read_text(encoding="utf-8").replace("<xmin>10</xmin>", "<xmin>ten</xmin>"),
                   encoding="utf-8")
    m = _voc_mapping(tmp_path, {"riped": "tomato__red"})
    with pytest.raises(ValueError, match="f1.xml"):
        voc_rows(raw, _source("agrob", mapping="m.toml"), m)
