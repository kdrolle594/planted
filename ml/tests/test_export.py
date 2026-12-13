import dataclasses
import hashlib
import json

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

from planted_ml.export import export_artifacts, export_onnx, int8_acceptable, quantize_int8
from planted_ml.preprocess import eval_tensor, load_rgb, preprocess_spec
from planted_ml.sources import UnshippableDataError
from planted_ml.train import load_checkpoint

VERSION = "2026-12-20.1"
MANIFEST_KEYS = {
    "model", "version", "file", "sha256", "bytes", "precision", "backbone", "input", "output",
    "labels", "unsupportedLabel", "notSureBelow", "metrics", "cropAnswer", "sources", "shipOk",
    "nonCommercial", "credits", "modelLicense",
}


def _session(path):
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def _export(tr, **kw):
    kw.setdefault("out_dir", tr.run_dir / "export")
    kw.setdefault("ship", False)
    kw.setdefault("sources_path", tr.sources)
    cfg = kw.pop("cfg", tr.cfg)
    return export_artifacts(cfg, tr.run_dir, tr.rows, kw.pop("version", VERSION), **kw)


def _calibration(tr):
    return json.loads((tr.run_dir / "calibration.json").read_text(encoding="utf-8"))


def test_onnx_matches_torch(trained_run, tmp_path):
    tr = trained_run
    model, _ = load_checkpoint(tr.run_dir / "best.pt")
    t = _calibration(tr)["temperature"]
    out = tmp_path / "fp32.onnx"
    assert export_onnx(model, t, tr.cfg.input_size, out) == out

    graph = onnx.load(str(out))
    assert any(o.domain in ("", "ai.onnx") and o.version == 17 for o in graph.opset_import)
    s = _session(out)
    (inp,) = s.get_inputs()
    assert inp.name == "image" and inp.shape == [1, 3, 32, 32] and inp.type == "tensor(float)"
    assert [o.name for o in s.get_outputs()] == ["probs"]

    for row in tr.rows[:8]:
        x = eval_tensor(load_rgb(row.path), tr.cfg)[None]
        with torch.no_grad():
            want = torch.softmax(model(x) / t, dim=1).numpy()
        got = s.run(None, {"image": x.numpy()})[0]
        assert got.shape == (1, 3)
        assert np.abs(got - want).max() <= 1e-4
        assert abs(got.sum() - 1.0) <= 1e-5


def test_quantize_int8_writes_qdq_model(trained_run, tmp_path):
    tr = trained_run
    model, _ = load_checkpoint(tr.run_dir / "best.pt")
    fp32 = export_onnx(model, 1.0, tr.cfg.input_size, tmp_path / "fp32.onnx")
    val = [r.path for r in tr.rows if r.split == "val"]
    q = quantize_int8(fp32, val, tr.cfg, tmp_path / "int8.onnx")
    ops = {n.op_type for n in onnx.load(str(q)).graph.node}
    assert {"QuantizeLinear", "DequantizeLinear"} <= ops
    s = _session(q)
    assert [i.name for i in s.get_inputs()] == ["image"]
    probs = s.run(None, {"image": eval_tensor(load_rgb(val[0]), tr.cfg)[None].numpy()})[0]
    assert probs.shape == (1, 3)
    assert abs(probs.sum() - 1.0) <= 1e-4  # softmax stays in float


def test_int8_decision_rule():
    targets = np.arange(200) % 3
    fp32 = targets.copy()  # 100% right
    assert int8_acceptable(fp32, fp32.copy(), targets)
    # 2 of 200 wrong: 1.0 point lower, 99.0% agreement -> still accepted (boundaries inclusive)
    int8 = fp32.copy()
    int8[:2] = (int8[:2] + 1) % 3
    assert int8_acceptable(fp32, int8, targets)
    # 3 of 200 wrong: 1.5 points lower -> rejected
    int8[:3] = (fp32[:3] + 1) % 3
    assert not int8_acceptable(fp32, int8, targets)
    # same accuracy but they disagree on 4 of 200 (98%) -> rejected
    fp32_half = targets.copy()
    fp32_half[:2] = (targets[:2] + 1) % 3  # fp32 wrong on 0,1
    int8_swap = targets.copy()
    int8_swap[2:4] = (targets[2:4] + 1) % 3  # int8 wrong on 2,3: same top-1, 4 disagreements
    assert not int8_acceptable(fp32_half, int8_swap, targets)
    # int8 better by more than a point is also "not within 1.0 point"
    worse = targets.copy()
    worse[:10] = (targets[:10] + 1) % 3
    assert not int8_acceptable(worse, targets, targets)
    with pytest.raises(ValueError):
        int8_acceptable(np.array([], dtype=int), np.array([], dtype=int), np.array([], dtype=int))


def test_artifacts_written(trained_run):
    tr = trained_run
    out = tr.run_dir / "export"
    manifest = _export(tr)
    _, meta = load_checkpoint(tr.run_dir / "best.pt")
    cal = _calibration(tr)
    metrics = json.loads((tr.run_dir / "metrics.json").read_text(encoding="utf-8"))

    assert (out / "model.onnx").exists()
    assert json.loads((out / "model-manifest.json").read_text(encoding="utf-8")) == manifest
    assert set(manifest) == MANIFEST_KEYS

    labels = json.loads((out / "labels.json").read_text(encoding="utf-8"))
    assert [e["index"] for e in labels] == list(range(len(meta["labels"])))
    assert [e["label"] for e in labels] == meta["labels"]
    by_label = {e["label"]: e for e in labels}
    assert by_label["papaya__mature_green"] == {
        "index": meta["labels"].index("papaya__mature_green"), "label": "papaya__mature_green",
        "kind": "stage", "crop": "papaya", "part": "mature_green",
    }
    assert by_label["not_a_supported_fruit"]["kind"] == "unsupported"
    assert by_label["not_a_supported_fruit"]["crop"] is None
    assert by_label["not_a_supported_fruit"]["part"] is None

    assert manifest["model"] == "fruit"
    assert manifest["version"] == VERSION
    assert manifest["file"] == "model.onnx"
    assert manifest["labels"] == "labels.json"
    assert manifest["backbone"] == meta["backbone"]
    assert manifest["input"] == {
        "name": "image", "shape": [1, 3, 32, 32], "preprocess": preprocess_spec(tr.cfg),
    }
    assert manifest["output"] == {"name": "probs", "calibrated": True, "temperature": cal["temperature"]}
    assert manifest["unsupportedLabel"] == "not_a_supported_fruit"
    assert manifest["notSureBelow"] == cal["cutoff"]
    assert manifest["metrics"] == {
        "top1": metrics["top1"], "top3": metrics["top3"], "cropTop1": metrics["crop_top1"],
        "eceAfter": metrics["ece_after"], "notSureRate": metrics["not_sure_rate"], "testSet": "yard",
    }
    assert manifest["sources"] == meta["sources"] == ["lab-a", "lab-b"]
    assert manifest["shipOk"] is False
    assert isinstance(manifest["cropAnswer"], str) and "crop" in manifest["cropAnswer"]

    # precision says what was shipped
    ops = {n.op_type for n in onnx.load(str(out / "model.onnx")).graph.node}
    assert manifest["precision"] in ("int8", "fp32")
    assert ("QuantizeLinear" in ops) == (manifest["precision"] == "int8")


def test_sha256_matches_file(trained_run):
    manifest = _export(trained_run)
    data = (trained_run.run_dir / "export" / "model.onnx").read_bytes()
    assert manifest["sha256"] == hashlib.sha256(data).hexdigest()
    assert manifest["bytes"] == len(data)


def test_ship_ok_when_all_sources_cleared(trained_run, tmp_path):
    manifest = _export(trained_run, ship=True, out_dir=tmp_path / "out")
    assert manifest["shipOk"] is True


def test_ship_refused_names_source(trained_run, tmp_path, make_sources):
    sources = make_sources(tmp_path / "blocked.toml", {"lab-a": True, "lab-b": False})
    out = tmp_path / "out"
    with pytest.raises(UnshippableDataError, match="lab-b"):
        _export(trained_run, ship=True, out_dir=out, sources_path=sources)
    assert not (out / "model.onnx").exists()
    assert not out.exists()  # refused before writing anything


def test_ship_refuses_unregistered_source(trained_run, tmp_path, make_sources):
    sources = make_sources(tmp_path / "partial.toml", {"lab-a": True})
    with pytest.raises(UnshippableDataError, match="lab-b"):
        _export(trained_run, ship=True, out_dir=tmp_path / "out", sources_path=sources)


def test_too_big_refused(trained_run, tmp_path):
    cfg = dataclasses.replace(trained_run.cfg, max_model_mb=0.001)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="0.001") as err:
        _export(trained_run, cfg=cfg, out_dir=out)
    assert "limit" in str(err.value)
    assert not (out / "model.onnx").exists()


def test_parity_fixture(trained_run):
    tr = trained_run
    _export(tr)
    out = tr.run_dir / "export"
    parity = json.loads((out / "parity" / "parity.json").read_text(encoding="utf-8"))
    assert [p["file"] for p in parity] == ["0.jpg", "1.jpg", "2.jpg"]
    s = _session(out / "model.onnx")
    for entry in parity:
        x = eval_tensor(load_rgb(out / "parity" / entry["file"]), tr.cfg)[None]
        assert entry["inputSum"] == pytest.approx(float(x.sum()), rel=1e-6)
        assert entry["inputFirst10"] == pytest.approx(x.flatten()[:10].tolist(), abs=1e-6)
        probs = s.run(None, {"image": x.numpy()})[0][0]
        top = entry["probsTop5"]
        assert len(top) == 3  # min(5, classes)
        assert [i for i, _ in top] == list(np.argsort(-probs, kind="stable")[:3])
        assert [p for _, p in top] == pytest.approx([float(probs[i]) for i, _ in top], abs=1e-6)


def test_non_finite_temperature_in_calibration_is_refused(trained_run, tmp_path):
    tr = trained_run
    cal = _calibration(tr)
    cal["temperature"] = float("nan")
    (tr.run_dir / "calibration.json").write_text(json.dumps(cal), encoding="utf-8")
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="temperature"):
        _export(tr, out_dir=out)
    assert not out.exists()


@pytest.mark.parametrize(
    "version", ["2026-12-20", "2026-12-20.", "26-12-20.1", "2026-12-20.x", "2026-13-01.1",
                "2026-02-30.1", " 2026-12-20.1", "2026-12-20.1\n"]
)
def test_bad_version_refused(trained_run, tmp_path, version):
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="version"):
        _export(trained_run, version=version, out_dir=out)
    assert not out.exists()


# --- CLI ------------------------------------------------------------------------------------


def _cells(line):
    import re

    return [c.strip() for c in re.split(r"(?<!\\)\|", line.strip())[1:-1]]


def test_cli_export_end_to_end(trained_run, capsys):
    from planted_ml.__main__ import main

    tr = trained_run
    before = tr.experiments.read_text(encoding="utf-8").splitlines()
    assert _cells(before[-1])[1:3] == ["fruit", "r1"] and _cells(before[-1])[10] == ""
    code = main(["export", "--config", str(tr.config), "--manifest", str(tr.manifest),
                 "--run", str(tr.run_dir), "--version", VERSION, "--ship",
                 "--sources", str(tr.sources), "--experiments", str(tr.experiments)])
    out = capsys.readouterr().out
    assert code == 0
    model = tr.run_dir / "export" / "model.onnx"
    manifest = json.loads((tr.run_dir / "export" / "model-manifest.json").read_text(encoding="utf-8"))
    assert manifest["shipOk"] is True
    assert str(model) in out
    after = tr.experiments.read_text(encoding="utf-8").splitlines()
    assert after[:-1] == before[:-1]
    assert _cells(after[-1])[10] == f"{model.stat().st_size / 1024 / 1024:.1f}"


def test_cli_export_errors(trained_run, tmp_path, capsys, make_sources):
    from planted_ml.__main__ import main

    tr = trained_run
    base = ["export", "--config", str(tr.config), "--manifest", str(tr.manifest),
            "--run", str(tr.run_dir), "--experiments", str(tr.experiments)]
    before = tr.experiments.read_text(encoding="utf-8")
    assert main(base + ["--version", "2026-12-20", "--sources", str(tr.sources)]) == 1
    assert "error:" in capsys.readouterr().err
    blocked = make_sources(tmp_path / "blocked.toml", {"lab-a": True, "lab-b": False})
    assert main(base + ["--version", VERSION, "--ship", "--sources", str(blocked)]) == 1
    err = capsys.readouterr().err
    assert "error:" in err and "lab-b" in err
    assert tr.experiments.read_text(encoding="utf-8") == before
    assert not (tr.run_dir / "export").exists()


# --- fix round 1: metadata, EXIF coverage, license gate -----------------------------------------

GPS_IFD = 0x8825
ORIENTATION = 0x0112


def _val_row(path, label="papaya__mature_green", source="lab-a"):
    from planted_ml.manifest import ManifestRow

    return ManifestRow(str(path), label, source, "lab", f"extra-{path.stem}", "val", f"x{path.stem}")


def _jpeg_segments(path):
    """(marker, payload) for every APPn/COM segment before the image data."""
    data = path.read_bytes()
    assert data[:2] == b"\xff\xd8"
    i, out = 2, []
    while i < len(data) and data[i] == 0xFF:
        marker = data[i + 1]
        if marker == 0xDA:  # start of scan
            break
        length = int.from_bytes(data[i + 2 : i + 4], "big")
        out.append((marker, data[i + 4 : i + 2 + length]))
        i += 2 + length
    return out


def _photo_with_metadata(path):
    from PIL import Image

    rng = np.random.default_rng(1)
    img = Image.fromarray(rng.integers(0, 256, size=(40, 56, 3), dtype=np.uint8), "RGB")
    exif = Image.Exif()
    exif[ORIENTATION] = 6
    exif[0x010F] = "SecretPhoneMaker"  # Make
    exif[0x0110] = "SecretPhoneModel"  # Model
    exif[0x0132] = "2026:12:01 10:00:00"  # DateTime
    exif[GPS_IFD] = {1: "N", 2: (25.0, 3.0, 0.0), 3: "W", 4: (77.0, 20.0, 0.0)}
    xmp = b'<x:xmpmeta xmlns:x="adobe:ns:meta/"><secret>yard location</secret></x:xmpmeta>'
    img.save(path, "JPEG", quality=95, exif=exif.tobytes(), xmp=xmp, comment=b"secret comment")
    # the source really carries what we must strip
    with Image.open(path) as check:
        assert check.getexif().get_ifd(GPS_IFD) and "xmp" in check.info
    return path


def test_parity_strips_photo_metadata_but_keeps_orientation(trained_run, tmp_path):
    from PIL import Image

    tr = trained_run
    photo = _photo_with_metadata(tmp_path / "phone.jpg")
    rows = [_val_row(photo)] + tr.rows  # first val row -> parity 0.jpg
    out = tmp_path / "out"
    export_artifacts(tr.cfg, tr.run_dir, rows, VERSION, out_dir=out, sources_path=tr.sources)
    parity_file = out / "parity" / "0.jpg"
    with Image.open(parity_file) as img:
        exif = img.getexif()
        assert dict(exif) == {ORIENTATION: 6}
        assert not exif.get_ifd(GPS_IFD)
        assert "xmp" not in img.info and "comment" not in img.info and "icc_profile" not in img.info
    segments = _jpeg_segments(parity_file)
    app1 = [p for m, p in segments if m == 0xE1]
    assert len(app1) == 1 and app1[0].startswith(b"Exif\x00\x00")
    assert not [m for m, _ in segments if m == 0xFE]  # no COM
    assert not [m for m, _ in segments if 0xE2 <= m <= 0xEF]  # no ICC/other APPn
    raw = parity_file.read_bytes()
    for secret in (b"SecretPhone", b"yard location", b"secret comment", b"2026:12:01"):
        assert secret not in raw
    parity = json.loads((out / "parity" / "parity.json").read_text(encoding="utf-8"))
    assert parity[0]["exifOrientation"] == 6
    x = eval_tensor(load_rgb(parity_file), tr.cfg)
    assert parity[0]["inputSum"] == pytest.approx(float(x.sum()), rel=1e-6)


def test_parity_includes_a_rotated_photo(trained_run, tmp_path, make_image):
    tr = trained_run
    rotated = make_image(tmp_path / "rotated.jpg", size=(60, 40), color=(30, 160, 60), exif_orientation=6)
    rows = tr.rows + [_val_row(rotated)]  # last val row: val_rows[:3] would miss it
    out = tmp_path / "out"
    export_artifacts(tr.cfg, tr.run_dir, rows, VERSION, out_dir=out, sources_path=tr.sources)
    parity = json.loads((out / "parity" / "parity.json").read_text(encoding="utf-8"))
    assert len(parity) == 3
    assert all("exifOrientation" in e for e in parity)
    turned = [e for e in parity if e["exifOrientation"] == 6]
    assert len(turned) == 1
    path = out / "parity" / turned[0]["file"]
    assert load_rgb(path).size == load_rgb(rotated).size == (40, 60)  # rotation still applies
    x = eval_tensor(load_rgb(path), tr.cfg)
    assert turned[0]["inputSum"] == pytest.approx(float(x.sum()), rel=1e-6)


def test_parity_entries_name_source_and_original_path(trained_run, tmp_path, make_image):
    tr = trained_run
    photo = make_image(tmp_path / "raw" / "lab-a" / "Healthy leaves" / "p1.jpg", size=(60, 50))
    rows = [_val_row(photo)] + tr.rows  # parity 0.jpg
    out = tmp_path / "out"
    export_artifacts(tr.cfg, tr.run_dir, rows, VERSION, out_dir=out, sources_path=tr.sources)
    parity = json.loads((out / "parity" / "parity.json").read_text(encoding="utf-8"))
    assert parity[0]["source"] == "lab-a"
    assert parity[0]["sourcePath"] == "Healthy leaves/p1.jpg"  # relative to the source's raw folder
    for entry in parity[1:]:
        # the fixture's photos don't sit under a folder named after their source: file name only
        assert entry["source"] in ("lab-a", "lab-b")
        assert entry["sourcePath"].endswith(".jpg") and "/" not in entry["sourcePath"]


@pytest.mark.parametrize("sources", [[], None])
def test_ship_refuses_checkpoint_without_sources(trained_run, tmp_path, sources):
    tr = trained_run
    best = tr.run_dir / "best.pt"
    ckpt = torch.load(best, weights_only=False)
    if sources is None:
        del ckpt["sources"]
    else:
        ckpt["sources"] = sources
    torch.save(ckpt, best)
    out = tmp_path / "out"
    with pytest.raises(UnshippableDataError, match="sources"):
        _export(tr, ship=True, out_dir=out)
    assert not (out / "model.onnx").exists()


def _odd_size_rows(tmp_path, n=3):
    """Val rows from a val-only source; 64x80 so their parity copies are recognisable."""
    from PIL import Image

    rows = []
    for i in range(n):
        path = tmp_path / "labc" / f"{i}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (64, 80), (200, 120, 30)).save(path, "JPEG")
        rows.append(_val_row(path, source="lab-c"))
    return rows


def _parity_sizes(out):
    from PIL import Image

    sizes = []
    for p in sorted((out / "parity").glob("*.jpg")):
        with Image.open(p) as img:
            sizes.append(img.size)
    return sizes


def test_ship_parity_uses_only_cleared_sources(trained_run, tmp_path, make_sources):
    tr = trained_run
    sources = make_sources(tmp_path / "s.toml", {"lab-a": True, "lab-b": True, "lab-c": False})
    rows = _odd_size_rows(tmp_path) + tr.rows  # lab-c rows come first
    shipped = tmp_path / "shipped"
    manifest = export_artifacts(tr.cfg, tr.run_dir, rows, VERSION, out_dir=shipped, ship=True,
                                sources_path=sources)
    assert manifest["shipOk"] is True
    assert len(_parity_sizes(shipped)) == 3
    assert (64, 80) not in _parity_sizes(shipped)
    # without --ship any val row may be used: unchanged behaviour
    loose = tmp_path / "loose"
    export_artifacts(tr.cfg, tr.run_dir, rows, VERSION, out_dir=loose, ship=False, sources_path=sources)
    assert (64, 80) in _parity_sizes(loose)


def test_ship_refused_when_no_cleared_val_rows(trained_run, tmp_path, make_sources):
    tr = trained_run
    sources = make_sources(tmp_path / "s.toml", {"lab-a": True, "lab-b": True, "lab-c": False})
    rows = [r for r in tr.rows if r.split != "val"] + _odd_size_rows(tmp_path)
    out = tmp_path / "out"
    with pytest.raises(UnshippableDataError, match="parity"):
        export_artifacts(tr.cfg, tr.run_dir, rows, VERSION, out_dir=out, ship=True, sources_path=sources)
    assert not out.exists()


# --- non-commercial sources ---------------------------------------------------------------


def test_ship_refuses_noncommercial_source_without_flag(trained_run, tmp_path, make_sources):
    sources = make_sources(tmp_path / "nc.toml", {"lab-a": True, "lab-b": True}, noncommercial={"lab-b"})
    out = tmp_path / "out"
    with pytest.raises(UnshippableDataError, match="lab-b.*non-commercial|non-commercial.*lab-b"):
        _export(trained_run, ship=True, out_dir=out, sources_path=sources)
    assert not out.exists()


def test_ship_noncommercial_with_flag_is_marked_and_credited(trained_run, tmp_path, make_sources):
    sources = make_sources(tmp_path / "nc.toml", {"lab-a": True, "lab-b": True}, noncommercial={"lab-b"})
    manifest = _export(trained_run, ship=True, out_dir=tmp_path / "out", sources_path=sources,
                       noncommercial_ok=True)
    assert manifest["shipOk"] is True and manifest["nonCommercial"] is True
    assert manifest["credits"] == [
        {"id": "lab-a", "license": "CC-BY-4.0", "url": "https://example.org/lab-a"},
        {"id": "lab-b", "license": "CC-BY-4.0", "url": "https://example.org/lab-b"},
    ]
    written = json.loads((tmp_path / "out" / "model-manifest.json").read_text(encoding="utf-8"))
    assert written["nonCommercial"] is True and written["credits"] == manifest["credits"]


def test_ship_without_noncommercial_sources_says_false_and_credits(trained_run, tmp_path):
    manifest = _export(trained_run, ship=True, out_dir=tmp_path / "out")
    assert manifest["nonCommercial"] is False
    assert [c["id"] for c in manifest["credits"]] == ["lab-a", "lab-b"]
    assert all(c["license"] and c["url"] for c in manifest["credits"])


def test_cli_noncommercial_flag(trained_run, tmp_path, capsys, make_sources):
    from planted_ml.__main__ import main

    tr = trained_run
    nc = make_sources(tmp_path / "nc.toml", {"lab-a": True, "lab-b": True}, noncommercial={"lab-b"})
    base = ["export", "--config", str(tr.config), "--manifest", str(tr.manifest),
            "--run", str(tr.run_dir), "--version", VERSION, "--ship", "--sources", str(nc),
            "--experiments", str(tr.experiments)]
    assert main(base) == 1
    assert "--noncommercial-ok" in capsys.readouterr().err
    assert main(base + ["--noncommercial-ok"]) == 0
    manifest = json.loads((tr.run_dir / "export" / "model-manifest.json").read_text(encoding="utf-8"))
    assert manifest["nonCommercial"] is True


def test_ship_nc_check_covers_parity_only_sources(trained_run, tmp_path, make_sources):
    tr = trained_run
    sources = make_sources(tmp_path / "s.toml", {"lab-a": True, "lab-b": True, "lab-c": True},
                           noncommercial={"lab-c"})
    rows = _odd_size_rows(tmp_path) + tr.rows  # lab-c is only in val, and comes first
    with pytest.raises(UnshippableDataError, match="lab-c"):
        export_artifacts(tr.cfg, tr.run_dir, rows, VERSION, out_dir=tmp_path / "a", ship=True,
                         sources_path=sources)
    manifest = export_artifacts(tr.cfg, tr.run_dir, rows, VERSION, out_dir=tmp_path / "b", ship=True,
                                sources_path=sources, noncommercial_ok=True)
    assert manifest["nonCommercial"] is True
    assert "lab-c" in [c["id"] for c in manifest["credits"]]


def test_non_ship_without_registry_says_noncommercial_unknown(trained_run, tmp_path):
    manifest = _export(trained_run, out_dir=tmp_path / "out", sources_path=tmp_path / "missing.toml")
    assert manifest["nonCommercial"] is None
    assert all(c["license"] is None for c in manifest["credits"])
    assert manifest["modelLicense"] is None


# --- ShareAlike sources (R10: PlantVillage is CC BY-SA 3.0) -------------------------------------


def test_share_alike_source_sets_model_license(trained_run, tmp_path, make_sources):
    sources = make_sources(tmp_path / "sa.toml", {"lab-a": True, "lab-b": True})
    text = sources.read_text(encoding="utf-8")
    head, lab_b = text.split('id = "lab-b"')
    sources.write_text(head + 'id = "lab-b"' + lab_b.replace("CC-BY-4.0", "CC BY-SA 3.0"), encoding="utf-8")
    manifest = _export(trained_run, ship=True, out_dir=tmp_path / "out", sources_path=sources)
    assert manifest["modelLicense"] == "CC-BY-SA-3.0"
    written = json.loads((tmp_path / "out" / "model-manifest.json").read_text(encoding="utf-8"))
    assert written["modelLicense"] == "CC-BY-SA-3.0"
    assert {"id": "lab-b", "license": "CC BY-SA 3.0", "url": "https://example.org/lab-b"} in manifest["credits"]


def test_no_share_alike_source_leaves_model_license_null(trained_run, tmp_path):
    manifest = _export(trained_run, ship=True, out_dir=tmp_path / "out")
    assert manifest["modelLicense"] is None
