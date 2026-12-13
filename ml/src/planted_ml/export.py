"""Export a trained, evaluated run as the files the app ships: model.onnx, labels.json,
model-manifest.json and a parity fixture for the app's preprocessing test.

The ONNX graph outputs calibrated probabilities, softmax(logits / T). It is int8 (QDQ,
per-channel) when that costs at most 1.0 point of top-1 on val and agrees with fp32 on
at least 99% of val images; otherwise it stays fp32.
"""

import datetime
import hashlib
import json
import math
import re
import shutil
import tempfile
import warnings
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

from planted_ml.config import REPO_ROOT, ModelConfig
from planted_ml.evaluate import unsupported_index
from planted_ml.manifest import ManifestRow
from planted_ml.preprocess import _has_transparency, eval_tensor, load_rgb, preprocess_spec
from planted_ml.sources import UnshippableDataError, assert_shippable, load_sources, looks_share_alike
from planted_ml.taxonomy import load_taxonomy
from planted_ml.train import load_checkpoint

OPSET = 17
MAX_VAL_IMAGES = 200
PARITY_IMAGES = 3
INT8_MAX_TOP1_DROP = 0.01  # "within 1.0 point", absolute
INT8_MIN_AGREEMENT = 0.99
_EPS = 1e-9  # so 0.99 - 0.98 counts as exactly one point
_MB = 1024 * 1024
_VERSION_RE = re.compile(r"\d{4}-\d{2}-\d{2}\.\d+")
_ORIENTATION = 0x0112  # EXIF Orientation
CROP_ANSWER = "sum of label probabilities per crop (labels.json crop field)"
# A ShareAlike source (PlantVillage, CC BY-SA 3.0, ruling R10) means the model must be
# released under the same licence.
SHARE_ALIKE_LICENSE = "CC-BY-SA-3.0"


class _Calibrated(torch.nn.Module):
    def __init__(self, model: torch.nn.Module, temperature: float):
        super().__init__()
        self.model = model
        self.temperature = float(temperature)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.model(image) / self.temperature, dim=1)


def export_onnx(model: torch.nn.Module, temperature: float, input_size: int, out: Path) -> Path:
    """Write `model` as ONNX: input "image" float32 [1,3,S,S] -> output "probs" = softmax(logits / T)."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    wrapped = _Calibrated(model.cpu().eval(), temperature).eval()
    dummy = torch.zeros(1, 3, input_size, input_size, dtype=torch.float32)
    with warnings.catch_warnings():
        # The dynamo exporter needs onnxscript, which we do not install; the TorchScript one is fine.
        warnings.filterwarnings("ignore", "You are using the legacy TorchScript", DeprecationWarning)
        # ...and that exporter calls torch's own deprecated setup_onnx_logging (torch 2.9+).
        warnings.filterwarnings(
            "ignore", "The feature will be removed", DeprecationWarning,
            r"torch\.onnx\._internal\.torchscript_exporter\.utils",
        )
        torch.onnx.export(
            wrapped,
            (dummy,),
            str(out),
            input_names=["image"],
            output_names=["probs"],
            opset_version=OPSET,
            do_constant_folding=True,
            dynamo=False,
        )
    return out


class _ImageReader(CalibrationDataReader):
    def __init__(self, images: list[Path], cfg: ModelConfig):
        self._images = iter(list(images))
        self._cfg = cfg

    def get_next(self) -> dict | None:
        path = next(self._images, None)
        if path is None:
            return None
        return {"image": eval_tensor(load_rgb(path), self._cfg)[None].numpy()}


def quantize_int8(fp32: Path, calib_images: list[Path], cfg: ModelConfig, out: Path) -> Path:
    """Static int8 quantization (QDQ, per-channel weights) calibrated on eval_tensor of `calib_images`.

    Only Conv/Gemm/MatMul are quantized; the temperature division and softmax stay float so the
    probabilities keep full resolution.
    """
    if not calib_images:
        raise ValueError("quantize_int8 needs at least one calibration image")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        prepped = Path(tmp) / "prepped.onnx"
        quant_pre_process(str(fp32), str(prepped))
        quantize_static(
            str(prepped),
            str(out),
            _ImageReader(calib_images, cfg),
            quant_format=QuantFormat.QDQ,
            per_channel=True,
            weight_type=QuantType.QInt8,
            activation_type=QuantType.QUInt8,
            op_types_to_quantize=["Conv", "Gemm", "MatMul"],
        )
    return out


def int8_acceptable(fp32_pred: np.ndarray, int8_pred: np.ndarray, targets: np.ndarray) -> bool:
    """True when int8 top-1 is within 1.0 point of fp32 (either way) and they agree on >= 99%."""
    fp32_pred, int8_pred, targets = (np.asarray(a) for a in (fp32_pred, int8_pred, targets))
    if len(targets) == 0:
        raise ValueError("no images to compare int8 with fp32 on")
    fp32_top1 = float((fp32_pred == targets).mean())
    int8_top1 = float((int8_pred == targets).mean())
    agreement = float((fp32_pred == int8_pred).mean())
    return abs(int8_top1 - fp32_top1) <= INT8_MAX_TOP1_DROP + _EPS and agreement >= INT8_MIN_AGREEMENT - _EPS


def _check_version(version: str) -> None:
    if not isinstance(version, str) or not _VERSION_RE.fullmatch(version):
        raise ValueError(f"version {version!r} must look like YYYY-MM-DD.N, e.g. 2026-12-20.1")
    try:
        datetime.date.fromisoformat(version.split(".")[0])
    except ValueError:
        raise ValueError(f"version {version!r}: {version.split('.')[0]} is not a real date") from None


def _read_json(path: Path, what: str) -> dict:
    if not path.exists():
        raise ValueError(f"no {path.name} in {path.parent}: run evaluate first ({what})")
    return json.loads(path.read_text(encoding="utf-8"))


def _session(path: Path) -> ort.InferenceSession:
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def _predict(session: ort.InferenceSession, inputs: list[np.ndarray]) -> np.ndarray:
    return np.array([int(session.run(None, {"image": x})[0][0].argmax()) for x in inputs], dtype=np.int64)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _orientation(path: Path) -> int | None:
    """The raw EXIF Orientation tag of an image file, or None if it has none."""
    with Image.open(path) as img:
        return img.getexif().get(_ORIENTATION)


def _write_parity_jpeg(src: Path, dst: Path) -> int:
    """Re-encode `src` as a JPEG whose only metadata is its EXIF Orientation; return that value.

    Parity files ship in the app and the repo is public, so GPS, camera make/model, timestamps,
    thumbnails, XMP, MakerNotes, ICC profiles and comments are all dropped. The pixels are not
    rotated: the Orientation tag is kept, so the app's EXIF handling is exercised as the user's
    photo would be.
    """
    with Image.open(src) as raw:
        orientation = raw.getexif().get(_ORIENTATION) or 1
        img = raw.convert("RGBA") if _has_transparency(raw) else raw
        if img.mode == "RGBA":
            canvas = Image.new("RGBA", img.size, (255, 255, 255, 255))
            img = Image.alpha_composite(canvas, img)
        pixels = np.asarray(img.convert("RGB"))
    clean = Image.fromarray(pixels, "RGB")  # fresh image: no .info carried over
    exif = Image.Exif()
    exif[_ORIENTATION] = orientation
    clean.save(dst, "JPEG", quality=95, exif=exif.tobytes())
    return int(orientation)


def _parity_rows(pool: list[ManifestRow]) -> list[ManifestRow]:
    """The first PARITY_IMAGES rows, swapping the last for an EXIF-rotated photo if none is rotated
    and the pool has one, so the app's orientation handling is always checked when it can be."""
    picks = list(pool[:PARITY_IMAGES])
    if any(_orientation(Path(r.path)) not in (None, 1) for r in picks):
        return picks
    for row in pool[PARITY_IMAGES:]:
        if _orientation(Path(row.path)) not in (None, 1):
            picks[-1] = row
            break
    return picks


def _source_path(row: ManifestRow) -> str:
    """The photo's path inside its source's raw folder (raw/<source>/...), or just its file name
    if the path has no folder named after the source. Never the full Drive path."""
    parts = Path(row.path).parts
    for i in range(len(parts) - 2, -1, -1):
        if parts[i] == row.source:
            return "/".join(parts[i + 1:])
    return Path(row.path).name


def _parity(model_path: Path, rows: list[ManifestRow], cfg: ModelConfig, parity_dir: Path) -> None:
    parity_dir.mkdir(parents=True, exist_ok=True)
    session = _session(model_path)
    entries = []
    for i, row in enumerate(rows):
        name = f"{i}.jpg"
        orientation = _write_parity_jpeg(Path(row.path), parity_dir / name)
        x = eval_tensor(load_rgb(parity_dir / name), cfg)[None].numpy()
        probs = session.run(None, {"image": x})[0][0]
        top = np.argsort(-probs, kind="stable")[: min(5, len(probs))]
        entries.append({
            "file": name,
            "source": row.source,
            "sourcePath": _source_path(row),
            "exifOrientation": orientation,
            "inputSum": float(x.sum(dtype=np.float64)),
            "inputFirst10": [float(v) for v in x.reshape(-1)[:10]],
            "probsTop5": [[int(k), float(probs[k])] for k in top],
        })
    (parity_dir / "parity.json").write_text(json.dumps(entries, indent=2), encoding="utf-8")


def export_artifacts(
    cfg: ModelConfig,
    run_dir: Path,
    manifest_rows: list[ManifestRow],
    version: str,
    out_dir: Path | None = None,
    ship: bool = False,
    sources_path: Path | None = None,
    noncommercial_ok: bool = False,
) -> dict:
    """Write model.onnx, labels.json, model-manifest.json and parity/ into out_dir; return the manifest.

    With ship=True, a run trained on a noncommercial source is refused unless noncommercial_ok;
    the manifest then says "nonCommercial": true. "credits" lists every training source.
    "modelLicense" is "CC-BY-SA-3.0" when any of them is ShareAlike, else null.

    Everything is built in a temporary folder first, so a refusal (unshippable data, model too
    big, bad version) leaves out_dir untouched.
    """
    _check_version(version)
    run_dir = Path(run_dir)
    out_dir = Path(out_dir) if out_dir is not None else run_dir / "export"
    best = run_dir / "best.pt"
    if not best.exists():
        raise ValueError(f"no checkpoint at {best}: train first")
    model, meta = load_checkpoint(best)
    if meta.get("config_name", cfg.name) != cfg.name:
        raise ValueError(f"checkpoint {best} is a {meta['config_name']} model but the config is {cfg.name}")
    if meta.get("input_size", cfg.input_size) != cfg.input_size:
        raise ValueError(
            f"checkpoint {best} was trained at {meta['input_size']}px but the config says {cfg.input_size}px"
        )
    all_val = [r for r in manifest_rows if r.split == "val"]
    if not all_val:
        raise ValueError("no val rows in the manifest: export needs them to check int8 and build parity")
    if ship:
        sources = meta.get("sources")
        if not sources:
            raise UnshippableDataError(
                f"checkpoint {best} lists no training sources, so their licenses cannot be checked"
            )
        sources = list(sources)
        registry = load_sources(Path(sources_path or REPO_ROOT / "ml/sources/sources.toml"), cfg.name)
        assert_shippable(sources, registry)
        # Parity photos ship in the app too: only from sources cleared for shipping (R8).
        parity_pool = [r for r in all_val if r.source in registry and registry[r.source].ship_ok]
        if not parity_pool:
            blocked = sorted({r.source for r in all_val})
            raise UnshippableDataError(
                "no val photo from a source cleared for shipping to use as a parity fixture; "
                f"val sources: {', '.join(blocked) or 'none'}"
            )
    else:
        sources = list(meta.get("sources", []))
        parity_pool = all_val
        registry_path = Path(sources_path or REPO_ROOT / "ml/sources/sources.toml")
        registry = load_sources(registry_path, cfg.name) if registry_path.exists() else None
    parity_rows = _parity_rows(parity_pool)
    # Parity photos ship with the model, so their sources count for licensing and credits too.
    used = sources + sorted({r.source for r in parity_rows} - set(sources))
    known = registry or {}
    if ship:
        nc = sorted(sid for sid in used if known[sid].noncommercial)
        if nc and not noncommercial_ok:
            raise UnshippableDataError(
                f"source(s) {', '.join(nc)} are licensed for non-commercial use only; pass "
                "--noncommercial-ok to ship a free, non-commercial app built on them"
            )
    credits = [
        {"id": sid, "license": known[sid].license, "url": known[sid].url}
        if sid in known else {"id": sid, "license": None, "url": None}
        for sid in used
    ]
    # None = unknown (no registry to check against, test-only export)
    non_commercial = None if registry is None else any(
        sid in known and known[sid].noncommercial for sid in used
    )
    share_alike = any(sid in known and looks_share_alike(known[sid].license) for sid in used)
    model_license = SHARE_ALIKE_LICENSE if share_alike else None

    calibration = _read_json(run_dir / "calibration.json", "temperature and cutoff")
    temperature = calibration.get("temperature")
    if not (isinstance(temperature, (int, float)) and math.isfinite(temperature) and temperature > 0):
        raise ValueError(
            f"calibration.json in {run_dir} has temperature {temperature!r}, not a positive number: "
            "rerun evaluate"
        )
    metrics = _read_json(run_dir / "metrics.json", "test metrics")
    labels = list(meta["labels"])
    taxonomy = load_taxonomy(cfg)
    unsup = unsupported_index(labels, taxonomy)

    val_rows = all_val[:MAX_VAL_IMAGES]
    targets = []
    for row in val_rows:
        if row.label not in labels:
            raise ValueError(f"val label {row.label!r} (row {row.path}) is not one of the checkpoint's labels")
        targets.append(labels.index(row.label))
    val_inputs = [eval_tensor(load_rgb(r.path), cfg)[None].numpy() for r in val_rows]

    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        fp32 = export_onnx(model, calibration["temperature"], cfg.input_size, stage / "fp32.onnx")
        int8 = quantize_int8(fp32, [Path(r.path) for r in val_rows], cfg, stage / "int8.onnx")
        fp32_pred = _predict(_session(fp32), val_inputs)
        int8_pred = _predict(_session(int8), val_inputs)
        precision = "int8" if int8_acceptable(fp32_pred, int8_pred, np.asarray(targets)) else "fp32"
        chosen = int8 if precision == "int8" else fp32

        size = chosen.stat().st_size
        if size > cfg.max_model_mb * _MB:
            raise ValueError(
                f"{precision} model.onnx is {size / _MB:.3f} MB, over the {cfg.max_model_mb:g} MB limit "
                f"(max_model_mb) for the {cfg.name} model"
            )

        files = stage / "out"
        files.mkdir()
        shutil.move(str(chosen), files / "model.onnx")
        label_entries = []
        for i, label in enumerate(labels):
            info = taxonomy.get(label)
            label_entries.append({
                "index": i,
                "label": label,
                "kind": getattr(info, "kind", None),
                "crop": getattr(info, "crop", None),
                "part": getattr(info, "part", None),
            })
        (files / "labels.json").write_text(json.dumps(label_entries, indent=2), encoding="utf-8")
        _parity(files / "model.onnx", parity_rows, cfg, files / "parity")

        s = cfg.input_size
        manifest = {
            "model": cfg.name,
            "version": version,
            "file": "model.onnx",
            "sha256": _sha256(files / "model.onnx"),
            "bytes": size,
            "precision": precision,
            "backbone": meta["backbone"],
            "input": {"name": "image", "shape": [1, 3, s, s], "preprocess": preprocess_spec(cfg)},
            "output": {"name": "probs", "calibrated": True, "temperature": calibration["temperature"]},
            "labels": "labels.json",
            "unsupportedLabel": None if unsup is None else labels[unsup],
            "notSureBelow": calibration["cutoff"],
            "metrics": {
                "top1": metrics["top1"],
                "top3": metrics["top3"],
                "cropTop1": metrics.get("crop_top1"),
                "eceAfter": metrics["ece_after"],
                "notSureRate": metrics["not_sure_rate"],
                "testSet": "+".join(r for r in cfg.test_roles if r != "negative"),
            },
            "cropAnswer": CROP_ANSWER,
            "sources": sources,
            "shipOk": bool(ship),
            "nonCommercial": non_commercial,
            "credits": credits,
            "modelLicense": model_license,
        }
        (files / "model-manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        out_dir.mkdir(parents=True, exist_ok=True)
        if (out_dir / "parity").exists():
            shutil.rmtree(out_dir / "parity")
        for item in files.iterdir():
            shutil.move(str(item), out_dir / item.name)
    return manifest
