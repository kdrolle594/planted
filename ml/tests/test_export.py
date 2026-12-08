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
