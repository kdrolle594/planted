import csv
import dataclasses
import hashlib

import pytest

from planted_ml.adapters import SORT, Row
from planted_ml.manifest import build_manifest
from planted_ml.sorting import SORT_COLUMNS, load_sorted
from planted_ml.taxonomy import LabelInfo


def _tax(*labels):
    return {l: LabelInfo(l, "stage", l.split("__")[0], l.split("__")[1], False) for l in labels}


def _sha(path):
    return hashlib.sha1(path.read_bytes()).hexdigest()


def _write_sorted(path, records, header=SORT_COLUMNS):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(records)
    return path


def test_load_sorted_reads_every_csv_and_ignores_blank_labels(tmp_path):
    d = tmp_path / "sorted"
    _write_sorted(d / "a.csv", [[1, "x/1.jpg", "aaa", "banana__young"], [2, "x/2.jpg", "bbb", ""]])
    _write_sorted(d / "b.csv", [[1, "y/1.jpg", "ccc", " skip "]])
    assert load_sorted(d) == {"aaa": "banana__young", "ccc": "skip"}


def test_load_sorted_missing_dir_is_empty(tmp_path):
    assert load_sorted(tmp_path / "nope") == {}


def test_load_sorted_refuses_bad_header_and_conflicts(tmp_path):
    bad = tmp_path / "bad"
    _write_sorted(bad / "a.csv", [[1, "f", "aaa", "x"]], header=("n", "file", "sha1", "label"))
    with pytest.raises(ValueError, match="a.csv"):
        load_sorted(bad)
    clash = tmp_path / "clash"
    _write_sorted(clash / "a.csv", [[1, "f", "aaa", "banana__young"]])
    _write_sorted(clash / "b.csv", [[1, "g", "aaa", "banana__filling"]])
    with pytest.raises(ValueError, match="aaa"):
        load_sorted(clash)


def test_sort_rows_take_hand_labels_and_unsorted_are_dropped(tmp_path, make_image, tiny_cfg):
    a = make_image(tmp_path / "a.jpg", color=(10, 20, 30))
    b = make_image(tmp_path / "b.jpg", color=(40, 50, 60))
    c = make_image(tmp_path / "c.jpg", color=(70, 80, 90))
    d = make_image(tmp_path / "d.jpg", color=(100, 110, 120))
    rows = [Row(str(p), SORT, "src", "field", f"g{i}") for i, p in enumerate((a, b, c, d))]
    sorted_labels = {_sha(a): "banana__young", _sha(b): "skip", _sha(d): "banana__nope"}
    cfg = dataclasses.replace(tiny_cfg, min_images_per_class=0)
    out, report = build_manifest(rows, _tax("banana__young"), cfg, sorted_labels=sorted_labels)
    assert [(r.path, r.label) for r in out] == [(str(a), "banana__young")]
    reasons = dict(report.dropped)
    assert reasons[str(b)] == "sorted as skip"
    assert reasons[str(c)] == "not sorted yet"
    assert reasons[str(d)] == "label not in taxonomy: banana__nope"


def test_hand_label_for_a_crop_the_source_does_not_cover_is_dropped(tmp_path, make_image, tiny_cfg):
    a = make_image(tmp_path / "a.jpg", color=(10, 20, 30))
    b = make_image(tmp_path / "b.jpg", color=(40, 50, 60))
    rows = [Row(str(a), SORT, "bunches", "field", "g1"), Row(str(b), SORT, "bunches", "field", "g2")]
    cfg = dataclasses.replace(tiny_cfg, min_images_per_class=0)
    out, report = build_manifest(
        rows, _tax("banana__young", "tomato__red"), cfg,
        sorted_labels={_sha(a): "banana__young", _sha(b): "tomato__red"},
        source_crops={"bunches": {"banana"}},
    )
    assert [r.label for r in out] == ["banana__young"]
    assert dict(report.dropped)[str(b)] == "hand label crop not in source: tomato__red"


def test_mapping_crops_lists_the_crops_a_mapping_uses(tmp_path):
    from planted_ml.adapters import mapping_crops

    m = tmp_path / "m.toml"
    m.write_text('roots = ["."]\n[classes]\nA = "banana__full"\nB = "sort"\nC = "skip"\n'
                 'D = "not_a_supported_fruit"\n', encoding="utf-8")
    assert mapping_crops(m) == {"banana"}


def test_sort_rows_without_any_labels_are_all_dropped(tmp_path, make_image, tiny_cfg):
    a = make_image(tmp_path / "a.jpg")
    cfg = dataclasses.replace(tiny_cfg, min_images_per_class=0)
    out, report = build_manifest([Row(str(a), SORT, "src", "field", "g")], _tax("banana__young"), cfg)
    assert out == [] and report.dropped == [(str(a), "not sorted yet")]


# ---- the sort-sheet command ----

SOURCES = '''[[sources]]
id = "bunches"
models = ["fruit"]
url = "https://example.org"
license = "CC BY 4.0"
license_quote = "q"
checked_on = "2026-12-10"
ship_ok = true
role = "field"
fetch = "manual"
mapping = "bunches.toml"
'''


def _sort_setup(tmp_path, make_image):
    raw = tmp_path / "raw"
    for i in range(3):
        make_image(raw / "bunches" / "Keep" / f"k{i}.jpg", color=(i * 40, 90, 30))
    make_image(raw / "bunches" / "Cut" / "c.jpg")
    maps = tmp_path / "maps"
    maps.mkdir()
    (maps / "bunches.toml").write_text('roots = ["."]\n[classes]\nKeep = "sort"\nCut = "banana__full"\n',
                                       encoding="utf-8")
    sources = tmp_path / "sources.toml"
    sources.write_text(SOURCES, encoding="utf-8")
    return raw, maps, sources


def _run_sheet(tmp_path, raw, maps, sources, sorted_dir, out):
    from planted_ml.__main__ import main
    from planted_ml.config import REPO_ROOT

    return main(["sort-sheet", "--config", str(REPO_ROOT / "ml/configs/fruit.toml"), "--raw", str(raw),
                 "--source", "bunches", "--out", str(out), "--sources", str(sources),
                 "--mappings", str(maps), "--sorted", str(sorted_dir)])


def test_sort_sheet_lists_only_sort_photos_and_keeps_labels_already_typed(tmp_path, make_image):
    raw, maps, sources = _sort_setup(tmp_path, make_image)
    k0 = raw / "bunches" / "Keep" / "k0.jpg"
    sorted_dir = tmp_path / "repo-sorted"
    _write_sorted(sorted_dir / "bunches.csv", [[1, "Keep/k0.jpg", _sha(k0), "banana__young"]])
    out = tmp_path / "sheets"
    assert _run_sheet(tmp_path, raw, maps, sources, sorted_dir, out) == 0

    with open(out / "bunches.csv", newline="", encoding="utf-8") as f:
        recs = list(csv.reader(f))
    assert tuple(recs[0]) == SORT_COLUMNS
    body = recs[1:]
    assert [r[0] for r in body] == ["1", "2", "3"]
    assert [r[1] for r in body] == ["Keep/k0.jpg", "Keep/k1.jpg", "Keep/k2.jpg"]
    assert body[0][3] == "banana__young" and body[1][3] == body[2][3] == ""
    sheets = sorted(out.glob("bunches-sheet-*.jpg"))
    assert sheets
    # the filled-in file loads straight back
    assert load_sorted(out)[_sha(k0)] == "banana__young"


def test_sort_sheet_keeps_unsaved_edits_in_the_out_csv_and_drive_wins_conflicts(tmp_path, make_image, capsys):
    raw, maps, sources = _sort_setup(tmp_path, make_image)
    k0, k1, k2 = (raw / "bunches" / "Keep" / f"k{i}.jpg" for i in range(3))
    sorted_dir = tmp_path / "repo-sorted"
    _write_sorted(sorted_dir / "bunches.csv", [[1, "Keep/k0.jpg", _sha(k0), "banana__young"],
                                               [2, "Keep/k1.jpg", _sha(k1), "banana__young"]])
    out = tmp_path / "sheets"
    # typed on Drive but never copied into the repo
    _write_sorted(out / "bunches.csv", [[2, "Keep/k1.jpg", _sha(k1), "banana__filling"],
                                        [3, "Keep/k2.jpg", _sha(k2), "skip"]])
    assert _run_sheet(tmp_path, raw, maps, sources, sorted_dir, out) == 0
    labels = load_sorted(out)
    assert labels == {_sha(k0): "banana__young", _sha(k1): "banana__filling", _sha(k2): "skip"}
    printed = capsys.readouterr().out
    assert "Keep/k1.jpg" in printed and "banana__filling" in printed and "banana__young" in printed


def test_sort_sheet_unmapped_folder_is_an_error_line(tmp_path, make_image, capsys):
    raw, maps, sources = _sort_setup(tmp_path, make_image)
    make_image(raw / "bunches" / "Mystery" / "m.jpg")
    assert _run_sheet(tmp_path, raw, maps, sources, tmp_path / "s", tmp_path / "o") == 1
    err = capsys.readouterr().err
    assert err.startswith("error:") and "Mystery" in err


def test_sort_sheet_unknown_source_or_no_sort_folders_fails(tmp_path, make_image, capsys):
    raw, maps, sources = _sort_setup(tmp_path, make_image)
    (maps / "bunches.toml").write_text('roots = ["."]\n[classes]\nKeep = "skip"\nCut = "banana__full"\n',
                                       encoding="utf-8")
    assert _run_sheet(tmp_path, raw, maps, sources, tmp_path / "s", tmp_path / "o") == 1
    assert "sort" in capsys.readouterr().err


def test_sort_sheet_draws_36_numbered_tiles_per_sheet(tmp_path, make_image):
    from PIL import Image

    from planted_ml.sorting import write_sort_sheet

    photos = []
    for i in range(40):
        p = make_image(tmp_path / "img" / f"{i}.jpg", color=(i * 5, 90, 30))
        photos.append((f"img/{i}.jpg", p, f"sha{i}"))
    _, sheets = write_sort_sheet(photos, {}, tmp_path / "out", "src")
    assert [s.name for s in sheets] == ["src-sheet-001.jpg", "src-sheet-002.jpg"]
    with Image.open(sheets[0]) as a, Image.open(sheets[1]) as b:
        assert a.size == (6 * 220, 6 * 240)  # 6 rows of 36, no title band
        assert b.size == (6 * 220, 1 * 240)  # the last 4 photos


# ---- the sample-sheet command (a look at random manifest photos per source and label) ----


def _sample_manifest(tmp_path, make_image):
    from planted_ml.manifest import ManifestRow, write_manifest

    rows = []
    groups = [("lab-src", "lab", "guava__green", 20), ("field-src", "field", "guava__green", 5),
              ("field-src", "field", "tomato__breaker", 3)]
    for source, role, label, n in groups:
        for i in range(n):
            p = make_image(tmp_path / "img" / source / label / f"{i}.jpg", color=(i * 10, 80, 40))
            rows.append(ManifestRow(str(p), label, source, role, f"{source}-{label}-{i}",
                                    "train" if i % 2 else "val", f"{source}{label}{i}"))
    manifest = tmp_path / "manifest.csv"
    write_manifest(rows, manifest)
    return rows, manifest


def test_write_sample_sheets_one_titled_sheet_per_source_and_label(tmp_path, make_image):
    from planted_ml.sorting import write_sample_sheets

    rows, _ = _sample_manifest(tmp_path, make_image)
    out = tmp_path / "samples"
    sheets = write_sample_sheets(rows, out, per=12, seed=0)
    assert sorted(s.name for s in sheets) == [
        "field-src__guava__green-sheet-001.jpg",
        "field-src__tomato__breaker-sheet-001.jpg",
        "lab-src__guava__green-sheet-001.jpg",
    ]


def test_sample_sheet_picks_are_random_but_repeatable(tmp_path, make_image):
    from planted_ml.sorting import pick_samples

    rows, _ = _sample_manifest(tmp_path, make_image)
    a = pick_samples(rows, per=12, seed=0)
    assert pick_samples(list(reversed(rows)), per=12, seed=0) == a  # input order doesn't matter
    assert [(k, len(v)) for k, v in a.items()] == [
        (("field-src", "field", "guava__green"), 5),
        (("field-src", "field", "tomato__breaker"), 3),
        (("lab-src", "lab", "guava__green"), 12),
    ]
    lab = a[("lab-src", "lab", "guava__green")]
    assert len({r.path for r in lab}) == 12
    assert pick_samples(rows, per=12, seed=1)[("lab-src", "lab", "guava__green")] != lab


def test_sample_sheet_title_band(tmp_path, make_image):
    from PIL import Image

    from planted_ml.sorting import write_sample_sheets

    rows, _ = _sample_manifest(tmp_path, make_image)
    sheets = write_sample_sheets(rows, tmp_path / "samples", per=12, seed=0)
    lab = next(s for s in sheets if s.name.startswith("lab-src"))
    with Image.open(lab) as img:
        assert img.size[1] > 2 * 240  # 12 tiles = 2 rows, plus the title band
        assert img.size[1] < 3 * 240


def test_cli_sample_sheet(tmp_path, make_image, capsys):
    from planted_ml.__main__ import main
    from planted_ml.config import REPO_ROOT

    _, manifest = _sample_manifest(tmp_path, make_image)
    out = tmp_path / "samples"
    argv = ["sample-sheet", "--config", str(REPO_ROOT / "ml/configs/fruit.toml"),
            "--manifest", str(manifest), "--out", str(out)]
    assert main(argv + ["--per", "4", "--seed", "3"]) == 0
    assert len(list(out.glob("*-sheet-*.jpg"))) == 3
    assert "3 sheet" in capsys.readouterr().out
    assert main(argv + ["--per", "0"]) == 1
    assert capsys.readouterr().err.startswith("error:")
    assert main(["sample-sheet", "--config", str(REPO_ROOT / "ml/configs/fruit.toml"),
                 "--manifest", str(tmp_path / "missing.csv"), "--out", str(out)]) == 1
    assert capsys.readouterr().err.startswith("error:")
