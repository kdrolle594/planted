"""Test-set evaluation: metrics, the crop answer, the gate, report files and the experiment log."""

import csv
import datetime
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from planted_ml.calibrate import ece
from planted_ml.config import ModelConfig
from planted_ml.taxonomy import LabelInfo

_CROP_KINDS = ("stage", "disease", "healthy")
_EXPERIMENT_COLUMNS = (
    "date", "model", "run", "backbone", "sources", "top-1", "top-3", "ECE after",
    "not sure", "unsupported accepted", "MB", "notes",
)


@dataclass
class EvalReport:
    model: str
    run: str
    backbone: str
    sources: list[str]
    labels: list[str]
    n_test: int
    top1: float
    top3: float
    ece_before: float
    ece_after: float
    temperature: float
    cutoff: float
    not_sure_rate: float  # test images shown as "not sure" (below cutoff or top-1 unsupported)
    unsupported_false_accept: float | None  # unsupported test images accepted as a crop; None if none
    per_class_recall: dict[str, float]  # labels with at least one test image
    per_crop: dict[str, tuple[int, float | None]]  # crop -> (n, top-1); None when n < judge_min_photos
    crop_top1: float | None  # crop answer right, over test images whose true label has a crop
    per_crop_id: dict[str, tuple[int, float | None]]  # crop -> (n, crop answer right); same rule
    confusion: np.ndarray  # [C, C], rows = truth, cols = predicted
    gate_passed: bool | None  # top3 >= cfg.gate_top3; None when no gate
    warnings: list[str]


def _infos(labels: list[str], taxonomy: dict[str, LabelInfo]) -> list[LabelInfo]:
    missing = [l for l in labels if l not in taxonomy]
    if missing:
        raise ValueError(f"label(s) not in the taxonomy: {', '.join(missing)}")
    return [taxonomy[l] for l in labels]


def unsupported_index(labels: list[str], taxonomy: dict[str, LabelInfo]) -> int | None:
    """Index of the label whose kind is "unsupported", or None if the model has no such class."""
    found = [i for i, info in enumerate(_infos(labels, taxonomy)) if info.kind == "unsupported"]
    if len(found) > 1:
        raise ValueError(f"more than one unsupported label: {', '.join(labels[i] for i in found)}")
    return found[0] if found else None


def _crop_of(info: LabelInfo) -> str | None:
    return info.crop if info.kind in _CROP_KINDS else None


def crop_probs(
    probs: np.ndarray, labels: list[str], taxonomy: dict[str, LabelInfo]
) -> tuple[list[str], np.ndarray]:
    """(sorted crop ids, [N, K] probability summed over each crop's labels); pests and unsupported have no crop."""
    probs = np.asarray(probs, dtype=np.float64)
    label_crops = [_crop_of(info) for info in _infos(labels, taxonomy)]
    crops = sorted({c for c in label_crops if c is not None})
    out = np.zeros((probs.shape[0], len(crops)), dtype=np.float64)
    for j, crop in enumerate(label_crops):
        if crop is not None:
            out[:, crops.index(crop)] += probs[:, j]
    return crops, out


def _judged(n: int, value: float, cfg: ModelConfig) -> tuple[int, float | None]:
    return (n, None) if n < cfg.judge_min_photos else (n, value)


def evaluate(
    test_probs: np.ndarray,
    test_targets: np.ndarray,
    labels: list[str],
    taxonomy: dict[str, LabelInfo],
    cfg: ModelConfig,
    temperature: float,
    cutoff: float,
    ece_before: float,
    run: str,
    backbone: str,
    sources: list[str],
) -> EvalReport:
    probs = np.asarray(test_probs, dtype=np.float64)
    targets = np.asarray(test_targets, dtype=np.int64)
    n, c = len(targets), len(labels)
    if n == 0:
        raise ValueError("no test images to evaluate")
    if probs.shape != (n, c):
        raise ValueError(f"probs shape {probs.shape} does not match {n} targets and {c} labels")
    infos = _infos(labels, taxonomy)
    unsup = unsupported_index(labels, taxonomy)

    top = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    right = top == targets
    # stable sort on -probs: ties go to the lower index, as argmax does
    top3_idx = np.argsort(-probs, axis=1, kind="stable")[:, : min(3, c)]
    in_top3 = (top3_idx == targets[:, None]).any(axis=1)

    confusion = np.zeros((c, c), dtype=np.int64)
    np.add.at(confusion, (targets, top), 1)
    per_class_recall = {
        labels[k]: float(right[targets == k].mean()) for k in range(c) if (targets == k).any()
    }

    predicted_unsup = top == unsup if unsup is not None else np.zeros(n, dtype=bool)
    accepted = ~predicted_unsup & (conf >= cutoff)
    false_accept = None
    if unsup is not None and (targets == unsup).any():
        false_accept = float(accepted[targets == unsup].mean())

    crops, cprobs = crop_probs(probs, labels, taxonomy)
    true_crop = np.array([_crop_of(infos[t]) for t in targets], dtype=object)
    pred_crop = (
        np.array([crops[k] for k in cprobs.argmax(axis=1)], dtype=object)
        if crops
        else np.full(n, None, dtype=object)
    )
    crop_right = pred_crop == true_crop
    has_crop = true_crop != None  # noqa: E711 (elementwise on an object array)
    crop_top1 = float(crop_right[has_crop].mean()) if has_crop.any() else None

    per_crop: dict[str, tuple[int, float | None]] = {}
    per_crop_id: dict[str, tuple[int, float | None]] = {}
    warnings: list[str] = []
    for crop in crops:
        m = true_crop == crop
        k = int(m.sum())
        if k == 0:
            per_crop[crop] = per_crop_id[crop] = (0, None)
            warnings.append(f"no test images for {crop}")
            continue
        per_crop[crop] = _judged(k, float(right[m].mean()), cfg)
        per_crop_id[crop] = _judged(k, float(crop_right[m].mean()), cfg)

    disease_crops = sorted({i.crop for i in infos if i.kind in ("disease", "healthy")})
    healthy_crops = {i.crop for i in infos if i.kind == "healthy"}
    for crop in disease_crops:
        if crop not in healthy_crops:
            warnings.append(f"{crop} has no healthy class")
    if cutoff >= 1.0:
        warnings.append("cutoff unreachable")

    top3 = float(in_top3.mean())
    return EvalReport(
        model=cfg.name,
        run=run,
        backbone=backbone,
        sources=list(sources),
        labels=list(labels),
        n_test=n,
        top1=float(right.mean()),
        top3=top3,
        ece_before=float(ece_before),
        ece_after=ece(probs, targets),
        temperature=float(temperature),
        cutoff=float(cutoff),
        not_sure_rate=float((~accepted).mean()),
        unsupported_false_accept=false_accept,
        per_class_recall=per_class_recall,
        per_crop=per_crop,
        crop_top1=crop_top1,
        per_crop_id=per_crop_id,
        confusion=confusion,
        gate_passed=None if cfg.gate_top3 is None else top3 >= cfg.gate_top3,
        warnings=warnings,
    )


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x * 100:.1f}%"


def gate_message(report: EvalReport, cfg: ModelConfig) -> str:
    if cfg.gate_top3 is None or report.gate_passed is None:
        return f"No gate for the {report.model} model (top-3 {_pct(report.top3)})."
    gate = f"{cfg.gate_top3 * 100:g}%"
    if report.gate_passed:
        return f"Gate passed: top-3 on field photos {_pct(report.top3)} ≥ {gate}"
    return (
        f"Gate NOT passed: top-3 on field photos {_pct(report.top3)} < {gate}; "
        "fix the data before building the scan screen"
    )


def _judged_cell(value: float | None) -> str:
    return "not judged yet" if value is None else _pct(value)


def _markdown(r: EvalReport) -> str:
    sentence = (
        f"Out of {r.n_test} test photos the right answer was first {_pct(r.top1)} of the time "
        f"and in the top three {_pct(r.top3)}."
    )
    if r.crop_top1 is not None:
        sentence += f" It named the right crop {_pct(r.crop_top1)} of the time."
    lines = [f"# {r.model} model: run {r.run}", "", sentence, ""]
    lines.append(
        f"It says \"not sure\" when it is less than {_pct(r.cutoff)} sure, or thinks the photo is not "
        f"a supported crop: that happened for {_pct(r.not_sure_rate)} of test photos."
    )
    if r.unsupported_false_accept is not None:
        lines.append(
            f"Of the test photos that were not a supported crop, {_pct(r.unsupported_false_accept)} "
            "were wrongly given a crop answer."
        )
    lines += [
        "",
        f"Backbone {r.backbone}, trained on {', '.join(r.sources) or 'no sources'}. "
        f"Temperature {r.temperature:.3f}; calibration error {r.ece_before:.3f} before, "
        f"{r.ece_after:.3f} after.",
        "",
    ]
    if r.gate_passed is not None:
        lines += [f"Gate: {'passed' if r.gate_passed else 'NOT passed'}.", ""]

    counts = {l: int(r.confusion[i].sum()) for i, l in enumerate(r.labels)}
    lines += ["## Per class", "", "| Label | Test photos | Recall |", "|---|---|---|"]
    for label in r.labels:
        recall = r.per_class_recall.get(label)
        lines.append(f"| {label} | {counts[label]} | {_pct(recall) if recall is not None else '-'} |")
    lines += ["", "## Per crop: right answer first", "", "| Crop | Test photos | Top-1 |", "|---|---|---|"]
    for crop, (n, v) in r.per_crop.items():
        lines.append(f"| {crop} | {n} | {_judged_cell(v)} |")
    lines += ["", "## Per crop: right crop named", "", "| Crop | Test photos | Crop right |", "|---|---|---|"]
    for crop, (n, v) in r.per_crop_id.items():
        lines.append(f"| {crop} | {n} | {_judged_cell(v)} |")
    lines.append("")
    if r.warnings:
        lines += ["## Warnings", ""] + [f"- {w}" for w in r.warnings] + [""]
    return "\n".join(lines)


def _metrics(r: EvalReport) -> dict:
    return {
        "model": r.model,
        "run": r.run,
        "backbone": r.backbone,
        "sources": r.sources,
        "labels": r.labels,
        "n_test": r.n_test,
        "top1": r.top1,
        "top3": r.top3,
        "ece_before": r.ece_before,
        "ece_after": r.ece_after,
        "temperature": r.temperature,
        "cutoff": r.cutoff,
        "not_sure_rate": r.not_sure_rate,
        "unsupported_false_accept": r.unsupported_false_accept,
        "crop_top1": r.crop_top1,
        "gate_passed": r.gate_passed,
        "per_class_recall": r.per_class_recall,
        "per_crop": {k: list(v) for k, v in r.per_crop.items()},
        "per_crop_id": {k: list(v) for k, v in r.per_crop_id.items()},
        "warnings": r.warnings,
    }


def write_report(report: EvalReport, run_dir: Path) -> None:
    """Write report.md, metrics.json and confusion.csv into run_dir."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "report.md").write_text(_markdown(report), encoding="utf-8")
    (run_dir / "metrics.json").write_text(json.dumps(_metrics(report), indent=2), encoding="utf-8")
    with open(run_dir / "confusion.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["", *report.labels])
        for label, row in zip(report.labels, report.confusion):
            w.writerow([label, *(int(x) for x in row)])


def _cell(text: str) -> str:
    return " ".join(str(text).split()).replace("|", "\\|")


def append_experiment(report: EvalReport, experiments_md: Path, size_mb: float | None, notes: str) -> None:
    """Append one row to the experiments table (columns as in its header)."""
    cells = [
        datetime.date.today().isoformat(),
        report.model,
        report.run,
        report.backbone,
        ", ".join(report.sources),
        _pct(report.top1),
        _pct(report.top3),
        f"{report.ece_after:.3f}",
        _pct(report.not_sure_rate),
        _pct(report.unsupported_false_accept),
        "" if size_mb is None else f"{size_mb:.1f}",
        notes,
    ]
    line = "| " + " | ".join(_cell(c) for c in cells) + " |\n"
    path = Path(experiments_md)
    if path.exists():
        existing = path.read_text(encoding="utf-8")
        prefix = "" if not existing or existing.endswith("\n") else "\n"
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        prefix = (
            "| " + " | ".join(_EXPERIMENT_COLUMNS) + " |\n"
            + "|" + "---|" * len(_EXPERIMENT_COLUMNS) + "\n"
        )
    with open(path, "a", encoding="utf-8", newline="") as f:
        f.write(prefix + line)


def _split_cells(line: str) -> list[str] | None:
    """Cells of a markdown table row (escaped pipes kept as written), or None if not a row."""
    s = line.strip()
    if not (s.startswith("|") and s.endswith("|") and len(s) > 1):
        return None
    parts = re.split(r"(?<!\\)\|", s)
    return [c.strip() for c in parts[1:-1]]


def set_experiment_size(experiments_md: Path, model: str, run: str, size_mb: float) -> None:
    """Fill the MB cell of the last row whose model and run match; print a note if none does."""
    path = Path(experiments_md)
    note = f"note: no row for the {model} model, run {run} in {path}; model size not logged"
    if not path.exists():
        print(note)
        return
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)
    want_model, want_run = _cell(model), _cell(run)
    i_model = _EXPERIMENT_COLUMNS.index("model")
    i_run = _EXPERIMENT_COLUMNS.index("run")
    i_mb = _EXPERIMENT_COLUMNS.index("MB")
    for k in range(len(lines) - 1, -1, -1):
        cells = _split_cells(lines[k])
        if (
            cells is not None
            and len(cells) == len(_EXPERIMENT_COLUMNS)
            and cells[i_model] == want_model
            and cells[i_run] == want_run
        ):
            cells[i_mb] = f"{size_mb:.1f}"
            ending = lines[k][len(lines[k].rstrip("\r\n")):]
            lines[k] = "| " + " | ".join(cells) + " |" + ending
            with open(path, "w", encoding="utf-8", newline="") as f:
                f.write("".join(lines))
            return
    print(note)
