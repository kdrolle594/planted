"""Export a trained, evaluated run as the files the app ships: model.onnx, labels.json,
model-manifest.json and a parity fixture for the app's preprocessing test.

The ONNX graph outputs calibrated probabilities, softmax(logits / T). It is int8 (QDQ,
per-channel) when that costs at most 1.0 point of top-1 on val and agrees with fp32 on
at least 99% of val images; otherwise it stays fp32.
"""

import datetime
import hashlib
import json
import re
import shutil
import tempfile
import warnings
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

from planted_ml.config import REPO_ROOT, ModelConfig
from planted_ml.evaluate import unsupported_index
from planted_ml.manifest import ManifestRow
from planted_ml.preprocess import eval_tensor, load_rgb, preprocess_spec
from planted_ml.sources import assert_shippable, load_sources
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
CROP_ANSWER = "sum of label probabilities per crop (labels.json crop field)"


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


def _copy_as_jpeg(src: Path, dst: Path) -> None:
    """Copy JPEGs byte for byte (EXIF and all); re-encode anything else after load_rgb."""
    with open(src, "rb") as f:
        is_jpeg = f.read(3) == b"\xff\xd8\xff"
    if is_jpeg:
        shutil.copyfile(src, dst)
    else:
        load_rgb(src).save(dst, "JPEG", quality=95)


def _parity(model_path: Path, val_rows: list[ManifestRow], cfg: ModelConfig, parity_dir: Path) -> None:
    parity_dir.mkdir(parents=True, exist_ok=True)
    session = _session(model_path)
    entries = []
    for i, row in enumerate(val_rows[:PARITY_IMAGES]):
        name = f"{i}.jpg"
        _copy_as_jpeg(Path(row.path), parity_dir / name)
        x = eval_tensor(load_rgb(parity_dir / name), cfg)[None].numpy()
        probs = session.run(None, {"image": x})[0][0]
        top = np.argsort(-probs, kind="stable")[: min(5, len(probs))]
        entries.append({
            "file": name,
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
) -> dict:
    """Write model.onnx, labels.json, model-manifest.json and parity/ into out_dir; return the manifest.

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
    sources = list(meta.get("sources", []))
    if ship:
        registry = load_sources(Path(sources_path or REPO_ROOT / "ml/sources/sources.toml"), cfg.name)
        assert_shippable(sources, registry)

    calibration = _read_json(run_dir / "calibration.json", "temperature and cutoff")
    metrics = _read_json(run_dir / "metrics.json", "test metrics")
    labels = list(meta["labels"])
    taxonomy = load_taxonomy(cfg)
    unsup = unsupported_index(labels, taxonomy)

    val_rows = [r for r in manifest_rows if r.split == "val"][:MAX_VAL_IMAGES]
    if not val_rows:
        raise ValueError("no val rows in the manifest: export needs them to check int8 and build parity")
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
        _parity(files / "model.onnx", val_rows, cfg, files / "parity")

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
        }
        (files / "model-manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        out_dir.mkdir(parents=True, exist_ok=True)
        if (out_dir / "parity").exists():
            shutil.rmtree(out_dir / "parity")
        for item in files.iterdir():
            shutil.move(str(item), out_dir / item.name)
    return manifest
