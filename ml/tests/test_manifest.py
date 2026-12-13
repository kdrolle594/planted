import dataclasses

import pytest

from planted_ml.adapters import Row
from planted_ml.manifest import (
    BuildReport,
    ManifestRow,
    build_manifest,
    collect_rows,
    labels_in,
    read_manifest,
    split_for,
    write_manifest,
)
from planted_ml.sources import Source
from planted_ml.taxonomy import LabelInfo


def _tax(*labels):
    return {l: LabelInfo(l, "stage", l.split("__")[0], l.split("__")[1], False) for l in labels}


def _color(i):
    return (i % 256, (i * 7) % 256, (i * 13) % 256)


def _rows(make_image, tmp_path, n, label="apple__ripe", role="field", prefix="g", group=None, start=0):
    out = []
    for i in range(start, start + n):
        p = make_image(tmp_path / f"{label}_{role}_{i}.jpg", color=_color(i + 1 + len(label)))
        out.append(Row(str(p), label, "src", role, group or f"{prefix}{i}"))
    return out


def test_photos_of_one_tracked_fruit_share_a_split(tmp_path, make_image, tiny_cfg):
    rows = _rows(make_image, tmp_path, 6, role="yard", group="tracker:f1")
    out, _ = build_manifest(rows, _tax("apple__ripe"), dataclasses.replace(tiny_cfg, min_images_per_class=0))
    assert len(out) == 6
    assert len({r.split for r in out}) == 1


def test_duplicate_keeps_test_eligible_copy(tmp_path, make_image, tiny_cfg):
    a = make_image(tmp_path / "a_lab.jpg", color=(1, 2, 3))
    b = tmp_path / "b_field.jpg"
    b.write_bytes(a.read_bytes())
    rows = [
        Row(str(a), "apple__ripe", "s1", "lab", "g1"),
        Row(str(b), "apple__ripe", "s2", "field", "g2"),
    ]
    cfg = dataclasses.replace(tiny_cfg, min_images_per_class=0)
    out, report = build_manifest(rows, _tax("apple__ripe"), cfg)
    assert [r.path for r in out] == [str(b)]
    assert report.dropped == [(str(a), f"duplicate of {b}")]


def test_duplicate_same_role_keeps_first_path(tmp_path, make_image, tiny_cfg):
    a = make_image(tmp_path / "a.jpg", color=(9, 9, 9))
    b = tmp_path / "b.jpg"
    b.write_bytes(a.read_bytes())
    rows = [Row(str(b), "apple__ripe", "s", "field", "g2"), Row(str(a), "apple__ripe", "s", "field", "g1")]
    out, _ = build_manifest(rows, _tax("apple__ripe"), dataclasses.replace(tiny_cfg, min_images_per_class=0))
    assert [r.path for r in out] == [str(a)]


def test_stale_stage_dropped_not_crashing(tmp_path, make_image, tiny_cfg):
    rows = _rows(make_image, tmp_path, 1, label="papaya__ripe_soft")
    out, report = build_manifest(rows, _tax("apple__ripe"), tiny_cfg)
    assert out == []
    assert report.dropped == [(rows[0].path, "label not in taxonomy: papaya__ripe_soft")]


def test_lab_rows_never_in_test(tmp_path, make_image, tiny_cfg):
    rows = _rows(make_image, tmp_path, 200, role="lab")
    out, _ = build_manifest(rows, _tax("apple__ripe"), tiny_cfg)
    assert len(out) > 150
    assert "test" not in {r.split for r in out}
    assert "val" in {r.split for r in out}


def test_small_class_dropped_and_reported(tmp_path, make_image, tiny_cfg):
    big = _rows(make_image, tmp_path, 60, label="apple__ripe", role="lab")
    gs = [f"x{i}" for i in range(500) if split_for("lab", f"x{i}", tiny_cfg) == "train"]
    one = make_image(tmp_path / "pear.jpg", color=(250, 1, 1))
    rows = big + [Row(str(one), "pear__ripe", "src", "lab", gs[0])]
    out, report = build_manifest(rows, _tax("apple__ripe", "pear__ripe"), tiny_cfg)
    assert "pear__ripe" not in labels_in(out)
    assert report.below_minimum == {"pear__ripe": 1}
    assert (str(one), "class below minimum (1)") in report.dropped
    assert "apple__ripe" in labels_in(out)


def test_unreadable_and_tiny_dropped(tmp_path, make_image, tiny_cfg):
    bad = tmp_path / "bad.jpg"
    bad.write_text("not an image")
    tiny = make_image(tmp_path / "tiny.jpg", size=(40, 40))
    rows = [
        Row(str(bad), "apple__ripe", "s", "field", "g1"),
        Row(str(tiny), "apple__ripe", "s", "field", "g2"),
    ]
    out, report = build_manifest(rows, _tax("apple__ripe"), tiny_cfg)
    assert out == []
    assert dict(report.dropped) == {str(bad): "unreadable", str(tiny): "too small"}


def test_exif_rotation_counts_for_size(tmp_path, make_image, tiny_cfg):
    p = make_image(tmp_path / "r.jpg", size=(200, 100), exif_orientation=6)
    out, _ = build_manifest(
        [Row(str(p), "apple__ripe", "s", "field", "g")],
        _tax("apple__ripe"),
        dataclasses.replace(tiny_cfg, min_images_per_class=0),
    )
    assert len(out) == 1


def test_split_rules(tiny_cfg):
    cfg = dataclasses.replace(tiny_cfg, test_roles=("yard", "field"))
    seen = {(role, split_for(role, f"g{i}", cfg)) for role in ("yard", "field", "lab") for i in range(300)}
    assert ("yard", "test") in seen and ("field", "test") in seen
    assert ("lab", "test") not in seen
    # lab is never test even if listed? lab only test when in test_roles
    cfg2 = dataclasses.replace(tiny_cfg, test_roles=("yard",))
    assert all(split_for("field", f"g{i}", cfg2) != "test" for i in range(300))


def test_split_is_stable(tmp_path, make_image, tiny_cfg):
    rows = _rows(make_image, tmp_path, 80, role="yard")
    a, _ = build_manifest(rows, _tax("apple__ripe"), tiny_cfg)
    b, _ = build_manifest(list(reversed(rows)), _tax("apple__ripe"), tiny_cfg)
    assert {r.path: r.split for r in a} == {r.path: r.split for r in b}


def test_manifest_roundtrip(tmp_path, make_image, tiny_cfg):
    rows = _rows(make_image, tmp_path, 40, role="field")
    out, _ = build_manifest(rows, _tax("apple__ripe"), tiny_cfg)
    path = tmp_path / "m" / "fruit.csv"
    write_manifest(out, path)
    assert path.read_text(encoding="utf-8").splitlines()[0] == "path,label,source,role,group,split,sha1"
    assert read_manifest(path) == out


def test_report_markdown(tmp_path, make_image, tiny_cfg):
    rows = _rows(make_image, tmp_path, 1, label="papaya__x")
    _, report = build_manifest(rows, _tax("apple__ripe"), tiny_cfg)
    report.below_minimum["pear__ripe"] = 3
    md = report.to_markdown()
    assert "label not in taxonomy: papaya__x" in md
    assert "pear__ripe" in md and "Not in the model yet" in md


def _src(sid, role, mapping, fetch="manual"):
    return Source(sid, ("fruit",), "u", "l", "", "", False, role, fetch, mapping)


def test_collect_rows_folder_tracker_and_missing(tmp_path, make_image, tiny_cfg, capsys):
    raw = tmp_path / "raw"
    make_image(raw / "fol" / "cls" / "a.jpg")
    mdir = tmp_path / "maps"
    mdir.mkdir()
    (mdir / "fol.toml").write_text('roots = ["."]\n[classes]\ncls = "apple__ripe"\n', encoding="utf-8")
    exp = raw / "yard" / "e1"
    make_image(exp / "p.jpg")
    (exp / "labels.csv").write_text(
        "photo_file,fruit_id,fruit_name,crop_id,stage_id,taken_on,picked_on,days_to_pick,width,height\n"
        "p.jpg,f1,x,apple,ripe,2026-01-01,,,300,200\n",
        encoding="utf-8",
    )
    sources = {
        "fol": _src("fol", "lab", "fol.toml"),
        "yard": _src("yard", "yard", None),
        "gone": _src("gone", "lab", "fol.toml"),
    }
    rows = collect_rows(tiny_cfg, sources, raw, mappings_dir=mdir)
    assert {r.source for r in rows} == {"fol", "yard"}
    assert "gone" in capsys.readouterr().out


def test_collect_rows_unmapped_non_yard_raises(tmp_path, tiny_cfg):
    (tmp_path / "bad").mkdir()
    with pytest.raises(ValueError, match="bad"):
        collect_rows(tiny_cfg, {"bad": _src("bad", "lab", None)}, tmp_path)


def _cli_manifest(tmp_path, raw, sorted_dir=None):
    from planted_ml.__main__ import main
    from planted_ml.config import REPO_ROOT

    argv = ["manifest", "--config", str(REPO_ROOT / "ml/configs/fruit.toml"), "--raw", str(raw),
            "--out", str(tmp_path / "out" / "manifest.csv"),
            "--sorted", str(sorted_dir or tmp_path / "no-sorted")]
    return main(argv)


def _tracker_export(raw, make_image, header=None):
    exp = raw / "fruit-tracker" / "planted-tracked-fruit-2026-12-01"
    make_image(exp / "p.jpg")
    head = header or ("photo_file,fruit_id,fruit_name,crop_id,stage_id,taken_on,picked_on,"
                      "days_to_pick,width,height")
    (exp / "labels.csv").write_text(head + "\np.jpg,f1,x,papaya,young_green,2026-01-01,,,300,200\n",
                                    encoding="utf-8")


def _assert_error_line(code, capsys, *words):
    err = capsys.readouterr().err
    assert code == 1
    assert err.startswith("error:") and "Traceback" not in err
    for w in words:
        assert w in err


def test_cli_manifest_bad_sorted_csv_is_an_error_line(tmp_path, make_image, capsys):
    raw = tmp_path / "raw"
    _tracker_export(raw, make_image)
    bad = tmp_path / "sorted"
    bad.mkdir()
    (bad / "x.csv").write_text("n,file,sha1,label\n1,a.jpg,aaa,banana__young\n", encoding="utf-8")
    _assert_error_line(_cli_manifest(tmp_path, raw, bad), capsys, "header")
    (bad / "x.csv").write_text("number,file,sha1,label\n1,a.jpg,aaa,banana__young\n2,b.jpg,aaa,skip\n",
                               encoding="utf-8")
    _assert_error_line(_cli_manifest(tmp_path, raw, bad), capsys, "aaa")


def test_cli_manifest_bad_tracker_header_is_an_error_line(tmp_path, make_image, capsys):
    raw = tmp_path / "raw"
    _tracker_export(raw, make_image, header="photo,fruit")
    _assert_error_line(_cli_manifest(tmp_path, raw), capsys, "header")


def test_cli_manifest_missing_voc_annotations_is_an_error_line(tmp_path, capsys):
    raw = tmp_path / "raw"
    (raw / "agrob-tomato" / "Dataset-Greenhouse_Tomato_AgRob").mkdir(parents=True)
    _assert_error_line(_cli_manifest(tmp_path, raw), capsys, "Annotations")


def test_cli_manifest_unmapped_name_is_an_error_line(tmp_path, capsys):
    from PIL import Image

    root = tmp_path / "raw" / "agrob-tomato" / "Dataset-Greenhouse_Tomato_AgRob"
    (root / "JPEGImages").mkdir(parents=True)
    (root / "Annotations").mkdir(parents=True)
    Image.new("RGB", (200, 200), (200, 40, 40)).save(root / "JPEGImages" / "a.jpg")
    (root / "Annotations" / "a.xml").write_text(
        "<annotation><filename>a.jpg</filename><object><name>purple</name><bndbox><xmin>20</xmin>"
        "<ymin>20</ymin><xmax>120</xmax><ymax>120</ymax></bndbox></object></annotation>", encoding="utf-8")
    _assert_error_line(_cli_manifest(tmp_path, tmp_path / "raw"), capsys, "purple")


def test_collect_rows_reads_box_annotated_sources(tmp_path, tiny_cfg):
    from PIL import Image

    raw = tmp_path / "raw"
    (raw / "boxes" / "set" / "JPEGImages").mkdir(parents=True)
    (raw / "boxes" / "set" / "Annotations").mkdir(parents=True)
    Image.new("RGB", (200, 200), (200, 40, 40)).save(raw / "boxes" / "set" / "JPEGImages" / "a.jpg")
    (raw / "boxes" / "set" / "Annotations" / "a.xml").write_text(
        "<annotation><filename>a.jpg</filename><object><name>ripe</name><bndbox><xmin>20</xmin>"
        "<ymin>20</ymin><xmax>120</xmax><ymax>120</ymax></bndbox></object></annotation>", encoding="utf-8")
    mdir = tmp_path / "maps"
    mdir.mkdir()
    (mdir / "boxes.toml").write_text('format = "voc"\nroots = ["set"]\n[classes]\nripe = "apple__ripe"\n',
                                     encoding="utf-8")
    rows = collect_rows(tiny_cfg, {"boxes": _src("boxes", "field", "boxes.toml")}, raw, mappings_dir=mdir)
    assert [(r.label, r.group) for r in rows] == [("apple__ripe", "boxes:set/JPEGImages/a.jpg")]
