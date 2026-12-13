import csv
import dataclasses
import datetime
import json
import re
import shutil

import numpy as np
import pytest

from planted_ml.calibrate import ece
from planted_ml.config import REPO_ROOT, load_config
from planted_ml.evaluate import (
    append_experiment,
    crop_probs,
    evaluate,
    gate_message,
    set_experiment_size,
    write_report,
)
from planted_ml.manifest import ManifestRow
from planted_ml.taxonomy import LabelInfo

FRUIT_CFG = load_config(REPO_ROOT / "ml/configs/fruit.toml")
DISEASE_CFG = load_config(REPO_ROOT / "ml/configs/disease.toml")

# index:        0                        1                       2                      3
FRUIT_LABELS = ["not_a_supported_fruit", "papaya__mature_green", "papaya__young_green", "tomato__red"]
FRUIT_TAX = {
    "not_a_supported_fruit": LabelInfo("not_a_supported_fruit", "unsupported", None, None, None),
    "papaya__mature_green": LabelInfo("papaya__mature_green", "stage", "papaya", "mature_green", True),
    "papaya__young_green": LabelInfo("papaya__young_green", "stage", "papaya", "young_green", False),
    "tomato__red": LabelInfo("tomato__red", "stage", "tomato", "red", True),
}


def _d(label: str) -> LabelInfo:
    """Disease-taxonomy LabelInfo, derived the same way taxonomy.py does."""
    if label == "unsupported":
        return LabelInfo(label, "unsupported", None, None, None)
    head, _, part = label.partition("__")
    if head == "pest":
        return LabelInfo(label, "pest", None, part, None)
    return LabelInfo(label, "healthy" if part == "healthy" else "disease", head, part, None)


def _dtax(labels):
    return {l: _d(l) for l in labels}


def _eval(probs, targets, labels, tax, cfg=FRUIT_CFG, cutoff=0.5, **kw):
    return evaluate(
        np.asarray(probs, dtype=np.float64),
        np.asarray(targets, dtype=np.int64),
        labels,
        tax,
        cfg,
        temperature=kw.pop("temperature", 1.0),
        cutoff=cutoff,
        ece_before=kw.pop("ece_before", 0.2),
        run=kw.pop("run", "r1"),
        backbone=kw.pop("backbone", "mobilenetv3_large_100"),
        sources=kw.pop("sources", ["src-a", "src-b"]),
    )


# 4 images over FRUIT_LABELS (U=0, PM=1, PY=2, TR=3)
KNOWN_PROBS = [
    [0.10, 0.60, 0.20, 0.10],  # truth PM: top-1 PM (right), in top-3
    [0.05, 0.50, 0.30, 0.15],  # truth PY: top-1 PM (wrong), top-3 = {PM, PY, TR} -> in
    [0.40, 0.30, 0.20, 0.10],  # truth TR: top-1 U (wrong), top-3 = {U, PM, PY} -> out
    [0.70, 0.10, 0.15, 0.05],  # truth U: top-1 U (right)
]
KNOWN_TARGETS = [1, 2, 3, 0]


def test_metrics_on_known_probs():
    r = _eval(KNOWN_PROBS, KNOWN_TARGETS, FRUIT_LABELS, FRUIT_TAX)
    assert r.n_test == 4
    assert r.top1 == pytest.approx(0.5)  # rows 0 and 3 right: 2/4
    assert r.top3 == pytest.approx(0.75)  # rows 0, 1, 3 have truth in top-3: 3/4
    # one image per class; PM and U right, PY and TR wrong
    assert r.per_class_recall == pytest.approx(
        {"not_a_supported_fruit": 1.0, "papaya__mature_green": 1.0,
         "papaya__young_green": 0.0, "tomato__red": 0.0}
    )
    # rows = truth, cols = predicted: U->U, PM->PM, PY->PM, TR->U
    assert r.confusion.tolist() == [
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 1, 0, 0],
        [1, 0, 0, 0],
    ]
    assert r.ece_before == 0.2
    assert r.ece_after == pytest.approx(ece(np.array(KNOWN_PROBS), np.array(KNOWN_TARGETS)))
    assert (r.model, r.run, r.backbone, r.sources) == ("fruit", "r1", "mobilenetv3_large_100", ["src-a", "src-b"])
    assert r.labels == FRUIT_LABELS
    assert (r.temperature, r.cutoff) == (1.0, 0.5)


def test_not_sure_and_false_accept():
    probs = [
        [0.02, 0.95, 0.02, 0.01],  # truth U, top-1 PM at 0.95 >= 0.6 -> accepted (false accept)
        [0.30, 0.55, 0.10, 0.05],  # truth U, top-1 PM at 0.55 < 0.6 -> not sure (not accepted)
        [0.10, 0.50, 0.30, 0.10],  # truth PM, conf 0.5 < 0.6 -> not sure
        [0.70, 0.10, 0.10, 0.10],  # truth TR, top-1 unsupported -> not sure
        [0.10, 0.10, 0.80, 0.00],  # truth PY, conf 0.8 -> accepted
    ]
    r = _eval(probs, [0, 0, 1, 3, 2], FRUIT_LABELS, FRUIT_TAX, cutoff=0.6)
    assert r.not_sure_rate == pytest.approx(0.6)  # rows 1, 2, 3 -> 3/5
    assert r.unsupported_false_accept == pytest.approx(0.5)  # of 2 unsupported, row 0 accepted -> 1/2

    only_first = _eval(probs[:1], [0], FRUIT_LABELS, FRUIT_TAX, cutoff=0.6)
    assert only_first.unsupported_false_accept == 1.0  # the brief's case: 1 of 1 accepted

    none_unsupported = _eval(probs[2:], [1, 3, 2], FRUIT_LABELS, FRUIT_TAX, cutoff=0.6)
    assert none_unsupported.unsupported_false_accept is None


def test_unsupported_class_found_by_kind_not_name():
    # same layout as the disease taxonomy, whose unsupported label is literally "unsupported"
    labels = ["tomato__early_blight", "tomato__healthy", "unsupported"]
    probs = [[0.1, 0.1, 0.8]]  # truth tomato__healthy, top-1 unsupported at 0.8
    r = _eval(probs, [1], labels, _dtax(labels), cfg=DISEASE_CFG, cutoff=0.5)
    assert r.not_sure_rate == 1.0  # top-1 unsupported counts as not sure despite 0.8 >= 0.5


def test_cutoff_unreachable_warns():
    r = _eval(KNOWN_PROBS, KNOWN_TARGETS, FRUIT_LABELS, FRUIT_TAX, cutoff=1.0)
    assert "cutoff unreachable" in r.warnings
    assert "cutoff unreachable" not in _eval(KNOWN_PROBS, KNOWN_TARGETS, FRUIT_LABELS, FRUIT_TAX).warnings


PAPAYA_PROBS = [
    [0.1, 0.7, 0.1, 0.1],  # truth PM: label right, crop papaya (0.8) right
    [0.1, 0.6, 0.2, 0.1],  # truth PY: label wrong (PM), crop papaya (0.8) right
    [0.1, 0.1, 0.1, 0.7],  # truth PM: label wrong (TR), crop tomato (0.7 > 0.2) wrong
]
PAPAYA_TARGETS = [1, 2, 1]


def test_per_crop_not_judged_below_minimum():
    cfg = dataclasses.replace(FRUIT_CFG, judge_min_photos=20)
    r = _eval(PAPAYA_PROBS, PAPAYA_TARGETS, FRUIT_LABELS, FRUIT_TAX, cfg=cfg)
    assert r.per_crop["papaya"] == (3, None)
    assert r.per_crop_id["papaya"] == (3, None)
    assert r.per_crop["tomato"] == (0, None)
    assert "no test images for tomato" in r.warnings
    assert "no test images for papaya" not in r.warnings

    judged = _eval(PAPAYA_PROBS, PAPAYA_TARGETS, FRUIT_LABELS, FRUIT_TAX,
                   cfg=dataclasses.replace(FRUIT_CFG, judge_min_photos=3))
    assert judged.per_crop["papaya"][0] == 3
    assert judged.per_crop["papaya"][1] == pytest.approx(1 / 3)  # only row 0 label-right
    assert judged.per_crop_id["papaya"][1] == pytest.approx(2 / 3)  # rows 0, 1 crop-right
    assert judged.crop_top1 == pytest.approx(2 / 3)


def test_gate():
    labels = ["tomato__early_blight", "tomato__healthy", "tomato__late_blight", "unsupported"]
    inside = [0.4, 0.3, 0.2, 0.1]  # truth 0 is top-1, so in top-3
    outside = [0.1, 0.4, 0.3, 0.2]  # truth 0 is 4th, not in top-3
    tax = _dtax(labels)

    r = _eval([inside] * 21 + [outside] * 4, [0] * 25, labels, tax, cfg=DISEASE_CFG)
    assert r.top3 == pytest.approx(0.84)  # 21/25
    assert r.gate_passed is False
    msg = gate_message(r, DISEASE_CFG)
    assert msg.startswith("Gate NOT passed: top-3 on field photos 84.0% < 85%")
    assert msg.endswith("fix the data before building the scan screen")

    ok = _eval([inside] * 22 + [outside] * 3, [0] * 25, labels, tax, cfg=DISEASE_CFG)
    assert ok.top3 == pytest.approx(0.88)  # 22/25
    assert ok.gate_passed is True
    assert gate_message(ok, DISEASE_CFG) == "Gate passed: top-3 on field photos 88.0% ≥ 85%"

    fruit = _eval(KNOWN_PROBS, KNOWN_TARGETS, FRUIT_LABELS, FRUIT_TAX)
    assert fruit.gate_passed is None
    assert "no gate" in gate_message(fruit, FRUIT_CFG).lower()


def test_crop_answer_sums_labels():
    labels = ["tomato__early_blight", "tomato__healthy", "potato__late_blight"]
    crops, p = crop_probs(np.array([[0.3, 0.3, 0.4]]), labels, _dtax(labels))
    assert crops == ["potato", "tomato"]
    assert p[0].tolist() == pytest.approx([0.4, 0.6])  # tomato = 0.3 + 0.3
    assert crops[int(p.argmax(axis=1)[0])] == "tomato"  # though the top label is potato__late_blight

    with_extras = ["pest__whitefly", "tomato__healthy", "unsupported"]
    crops2, p2 = crop_probs(np.array([[0.5, 0.2, 0.3]]), with_extras, _dtax(with_extras))
    assert crops2 == ["tomato"]  # pest and unsupported belong to no crop
    assert p2[0].tolist() == pytest.approx([0.2])


def test_crop_top1_skips_pests_and_unsupported():
    labels = ["tomato__healthy", "pest__whitefly", "unsupported"]
    probs = [
        [0.6, 0.2, 0.2],  # truth tomato__healthy -> crop tomato, right
        [0.5, 0.3, 0.2],  # truth pest: no crop, must not count
        [0.7, 0.1, 0.2],  # truth unsupported: no crop, must not count
    ]
    cfg = dataclasses.replace(DISEASE_CFG, judge_min_photos=1)
    r = _eval(probs, [0, 1, 2], labels, _dtax(labels), cfg=cfg)
    assert r.crop_top1 == 1.0  # 1/1; counting the other two would give 1/3
    assert r.per_crop_id == {"tomato": (1, 1.0)}

    no_crop = _eval(probs[1:], [1, 2], labels, _dtax(labels), cfg=cfg)
    assert no_crop.crop_top1 is None


def test_crop_without_healthy_class_warns():
    labels = ["potato__healthy", "potato__late_blight", "tomato__early_blight", "unsupported"]
    probs = [[0.1, 0.1, 0.7, 0.1], [0.7, 0.1, 0.1, 0.1]]
    r = _eval(probs, [2, 0], labels, _dtax(labels), cfg=DISEASE_CFG)
    assert "tomato has no healthy class" in r.warnings
    assert "potato has no healthy class" not in r.warnings

    fruit = _eval(KNOWN_PROBS, KNOWN_TARGETS, FRUIT_LABELS, FRUIT_TAX)
    assert not any("healthy" in w for w in fruit.warnings)


def _cells(line: str) -> list[str]:
    parts = re.split(r"(?<!\\)\|", line.strip())
    assert parts[0] == "" and parts[-1] == ""
    return [c.strip() for c in parts[1:-1]]


def _is_separator(line: str, n: int) -> bool:
    cells = _cells(line)
    return len(cells) == n and all(re.fullmatch(r":?-{3,}:?", c) for c in cells)


def test_report_files_and_experiment_row(tmp_path):
    r = _eval(KNOWN_PROBS, KNOWN_TARGETS, FRUIT_LABELS, FRUIT_TAX)
    run_dir = tmp_path / "run"
    write_report(r, run_dir)

    md = (run_dir / "report.md").read_text(encoding="utf-8")
    # plain language comes before any table
    assert "Out of 4 test photos the right answer was first 50.0% of the time and in the top three 75.0%." in md
    assert md.index("Out of 4") < md.index("|")
    assert "not judged yet" in md  # judge_min_photos 20 > the 1-2 photos per crop here
    assert "no test images for" not in md  # both crops have test images

    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    for key in ("top1", "top3", "ece_before", "ece_after", "temperature", "cutoff", "not_sure_rate",
                "unsupported_false_accept", "n_test", "crop_top1", "gate_passed",
                "per_class_recall", "per_crop", "per_crop_id", "warnings", "labels", "sources"):
        assert key in metrics, key
    assert metrics["top1"] == 0.5
    assert metrics["per_crop"]["papaya"] == [2, None]

    with open(run_dir / "confusion.csv", newline="", encoding="utf-8") as f:
        grid = list(csv.reader(f))
    assert grid[0][1:] == FRUIT_LABELS
    assert [row[0] for row in grid[1:]] == FRUIT_LABELS
    assert grid[3][1:] == ["0", "1", "0", "0"]  # papaya__young_green predicted as mature_green

    exp = tmp_path / "experiments.md"
    shutil.copy(REPO_ROOT / "ml/experiments.md", exp)
    before = exp.read_text(encoding="utf-8").splitlines()
    header = _cells(before[0])
    assert header[0] == "date" and header[-1] == "notes" and len(header) == 12
    assert _is_separator(before[1], 12)  # without it the log never renders as a table

    append_experiment(r, exp, None, "first | try")
    after = exp.read_text(encoding="utf-8").splitlines()
    assert after[:-1] == before
    assert len(after) >= 3 and _is_separator(after[1], 12)  # the new row sits below the separator
    row = dict(zip(header, _cells(after[-1])))
    assert len(_cells(after[-1])) == 12
    assert row["date"] == datetime.date.today().isoformat()
    assert row["model"] == "fruit"
    assert row["run"] == "r1"
    assert row["backbone"] == "mobilenetv3_large_100"
    assert row["sources"] == "src-a, src-b"
    assert row["top-1"] == "50.0%"
    assert row["top-3"] == "75.0%"
    assert row["ECE after"] == f"{r.ece_after:.3f}"
    # cutoff 0.5: row 2 top-1 is unsupported -> not sure; row 3 too; rows 0, 1 accepted -> 2/4
    assert row["not sure"] == "50.0%"
    assert row["unsupported accepted"] == "0.0%"  # row 3 truth U, top-1 U -> not accepted
    assert row["MB"] == ""
    assert row["notes"] == r"first \| try"

    append_experiment(r, exp, 4.31, "")  # one decimal: 4.31 -> "4.3"
    assert _cells(exp.read_text(encoding="utf-8").splitlines()[-1])[10] == "4.3"


def test_append_experiment_creates_missing_log(tmp_path):
    r = _eval(KNOWN_PROBS, KNOWN_TARGETS, FRUIT_LABELS, FRUIT_TAX)
    exp = tmp_path / "new" / "experiments.md"
    append_experiment(r, exp, None, "")
    lines = exp.read_text(encoding="utf-8").splitlines()
    real = (REPO_ROOT / "ml/experiments.md").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3  # header, separator, the row
    assert _cells(lines[0]) == _cells(real[0])  # same columns as the real log
    assert _is_separator(lines[1], 12)
    assert _cells(lines[2])[1:3] == ["fruit", "r1"]


# --- CLI ------------------------------------------------------------------------------------

LEARNER = "resnet10t"
CLI_COLORS = {"papaya__mature_green": (40, 160, 40), "not_a_supported_fruit": (200, 30, 200)}


def _tiny_config(tmp_path):
    text = (REPO_ROOT / "ml/configs/fruit.toml").read_text(encoding="utf-8")
    for key, value in {"epochs": 1, "batch_size": 4, "input_size": 32}.items():
        text = re.sub(rf"(?m)^{key} = .*$", f"{key} = {value}", text)
    path = tmp_path / "tiny.toml"
    path.write_text(text, encoding="utf-8")
    return path


def _cli_rows(tmp_path, make_image):
    rows = []
    for label, color in CLI_COLORS.items():
        for i in range(10):
            split = "train" if i < 6 else "val" if i < 8 else "test"
            path = make_image(tmp_path / "img" / label / f"{i}.jpg", size=(40, 40), color=color)
            rows.append(ManifestRow(str(path), label, f"src-{label[:6]}", "lab", f"{label}-{i}", split,
                                    f"{label}{i}"))
    return rows


def test_cli_evaluate_end_to_end(tmp_path, make_image, capsys):
    from planted_ml.__main__ import main
    from planted_ml.manifest import labels_in, write_manifest
    from planted_ml.train import train

    config = _tiny_config(tmp_path)
    cfg = load_config(config)
    rows = _cli_rows(tmp_path, make_image)
    manifest = tmp_path / "manifest.csv"
    write_manifest(rows, manifest)
    run = tmp_path / "runs" / "fruit" / "r1"
    train(cfg, rows, labels_in(rows), LEARNER, run, pretrained=False, device="cpu")
    exp = tmp_path / "experiments.md"
    shutil.copy(REPO_ROOT / "ml/experiments.md", exp)
    n_before = len(exp.read_text(encoding="utf-8").splitlines())
    capsys.readouterr()

    code = main(["evaluate", "--config", str(config), "--manifest", str(manifest),
                 "--run", str(run), "--experiments", str(exp)])
    out = capsys.readouterr().out
    assert code == 0
    cal = json.loads((run / "calibration.json").read_text(encoding="utf-8"))
    assert set(cal) == {"temperature", "cutoff", "ece_before_val", "ece_after_val"}
    assert 0.05 <= cal["temperature"] <= 20.0
    for name in ("report.md", "metrics.json", "confusion.csv"):
        assert (run / name).exists(), name
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["n_test"] == 4  # 2 test rows per label
    assert metrics["temperature"] == cal["temperature"]
    assert metrics["cutoff"] == cal["cutoff"]
    lines = exp.read_text(encoding="utf-8").splitlines()
    assert len(lines) == n_before + 1
    assert _cells(lines[-1])[1:4] == ["fruit", "r1", LEARNER]
    assert "no gate" in out.lower()


def test_cli_evaluate_missing_checkpoint(tmp_path, make_image, capsys):
    from planted_ml.__main__ import main
    from planted_ml.manifest import write_manifest

    manifest = tmp_path / "manifest.csv"
    write_manifest(_cli_rows(tmp_path, make_image), manifest)
    code = main(["evaluate", "--config", str(_tiny_config(tmp_path)), "--manifest", str(manifest),
                 "--run", str(tmp_path / "nope"), "--experiments", str(tmp_path / "exp.md")])
    assert code == 1
    assert "error:" in capsys.readouterr().err
    assert not (tmp_path / "exp.md").exists()


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 0.0, -1.0])
def test_cli_evaluate_refuses_a_broken_temperature(trained_run, monkeypatch, capsys, bad):
    import planted_ml.calibrate
    from planted_ml.__main__ import main

    tr = trained_run
    before = (tr.run_dir / "calibration.json").read_text(encoding="utf-8")
    log_before = tr.experiments.read_text(encoding="utf-8")
    monkeypatch.setattr(planted_ml.calibrate, "fit_temperature", lambda logits, targets: bad)
    code = main(["evaluate", "--config", str(tr.config), "--manifest", str(tr.manifest),
                 "--run", str(tr.run_dir), "--experiments", str(tr.experiments)])
    err = capsys.readouterr().err
    assert code == 1
    assert err.startswith("error:") and "temperature" in err
    assert (tr.run_dir / "calibration.json").read_text(encoding="utf-8") == before
    assert tr.experiments.read_text(encoding="utf-8") == log_before


# --- set_experiment_size ----------------------------------------------------------------------


def _log_with_rows(tmp_path):
    exp = tmp_path / "experiments.md"
    shutil.copy(REPO_ROOT / "ml/experiments.md", exp)
    fruit = _eval(KNOWN_PROBS, KNOWN_TARGETS, FRUIT_LABELS, FRUIT_TAX, run="r1")
    disease = dataclasses.replace(fruit, model="disease")
    append_experiment(fruit, exp, None, "first")
    append_experiment(disease, exp, None, "same run name, other model")
    append_experiment(fruit, exp, None, "second")
    append_experiment(disease, exp, None, "other model, last row")
    return exp


def test_set_experiment_size_updates_last_matching_row(tmp_path):
    exp = _log_with_rows(tmp_path)
    before = exp.read_text(encoding="utf-8").splitlines()
    set_experiment_size(exp, "fruit", "r1", 4.31)
    after = exp.read_text(encoding="utf-8").splitlines()
    assert len(after) == len(before)
    changed = [i for i, (a, b) in enumerate(zip(before, after)) if a != b]
    assert changed == [len(before) - 2]  # the second fruit row, not the disease row after it
    cells = _cells(after[-2])
    assert cells[1:3] == ["fruit", "r1"] and cells[10] == "4.3" and cells[11] == "second"
    assert _cells(before[-2])[:10] == cells[:10]

    set_experiment_size(exp, "disease", "r1", 12.0)
    assert _cells(exp.read_text(encoding="utf-8").splitlines()[-1])[10] == "12.0"


def test_set_experiment_size_no_match_is_a_note(tmp_path, capsys):
    exp = _log_with_rows(tmp_path)
    before = exp.read_text(encoding="utf-8")
    set_experiment_size(exp, "fruit", "r2", 1.0)
    set_experiment_size(tmp_path / "missing.md", "fruit", "r1", 1.0)
    assert exp.read_text(encoding="utf-8") == before
    assert not (tmp_path / "missing.md").exists()
    assert "no row" in capsys.readouterr().out
