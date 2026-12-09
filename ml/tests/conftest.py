import dataclasses
import re
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from planted_ml.config import REPO_ROOT, load_config


@pytest.fixture
def make_image():
    def _make(path, size=(300, 200), color=(120, 160, 90), exif_orientation=None) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        img = Image.new("RGB", size, color)
        kwargs = {}
        if exif_orientation is not None:
            exif = img.getexif()
            exif[0x0112] = exif_orientation
            kwargs["exif"] = exif
        img.save(path, "JPEG", **kwargs)
        return path

    return _make


_TINY = {
    "epochs": 2,
    "batch_size": 4,
    "min_images_per_class": 2,
    "input_size": 32,
    "backbones": ("mobilenetv3_small_050",),
}


@pytest.fixture
def tiny_cfg():
    return dataclasses.replace(load_config(REPO_ROOT / "ml/configs/fruit.toml"), **_TINY)


# --- a trained, evaluated run (export tests) ---------------------------------------------------

RUN_LABELS = {  # label -> (base colour, source id)
    "papaya__young_green": ((40, 150, 40), "lab-a"),
    "papaya__mature_green": ((190, 200, 60), "lab-a"),
    "not_a_supported_fruit": ((180, 40, 180), "lab-b"),
}

_SOURCE_TOML = """[[sources]]
id = "{id}"
models = ["fruit"]
url = "https://example.org/{id}"
license = "{license}"
license_quote = "{quote}"
checked_on = "{checked}"
ship_ok = {ship_ok}
role = "lab"
fetch = "manual"
mapping = "{id}.toml"
"""


def write_sources(path: Path, ship_ok: dict[str, bool], noncommercial: frozenset = frozenset()) -> Path:
    """A sources.toml registering each id for the fruit model, cleared for shipping or not.

    Ids in `noncommercial` get noncommercial = true.
    """
    parts = []
    for sid, ok in ship_ok.items():
        parts.append(_SOURCE_TOML.format(
            id=sid,
            license="CC-BY-4.0" if ok else "CC-BY-NC-4.0",
            quote="You may share and adapt." if ok else "",
            checked="2026-12-01" if ok else "",
            ship_ok="true" if ok else "false",
        ) + ("noncommercial = true\n" if sid in noncommercial else ""))
    path = Path(path)
    path.write_text("\n".join(parts), encoding="utf-8")
    return path


@pytest.fixture
def make_sources():
    return write_sources


def _noisy_jpeg(path: Path, color, rng: np.random.Generator) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    base = np.asarray(color, dtype=np.int16)
    arr = np.clip(base + rng.integers(-40, 41, size=(40, 48, 3)), 0, 255).astype(np.uint8)
    Image.fromarray(arr, "RGB").save(path, "JPEG", quality=95)
    return path


@pytest.fixture(scope="session")
def _trained_run_template(tmp_path_factory):
    """Train once per session (train() + the evaluate CLI); trained_run copies the result."""
    from planted_ml.__main__ import main
    from planted_ml.manifest import ManifestRow, labels_in, write_manifest
    from planted_ml.train import train

    root = tmp_path_factory.mktemp("trained_run")
    rng = np.random.default_rng(0)
    rows = []
    for label, (color, source) in RUN_LABELS.items():
        for i in range(10):
            split = "train" if i < 6 else "val" if i < 8 else "test"
            path = _noisy_jpeg(root / "img" / label / f"{i}.jpg", color, rng)
            rows.append(ManifestRow(str(path), label, source, "lab", f"{label}-{i}", split, f"{label}{i}"))
    manifest = root / "manifest.csv"
    write_manifest(rows, manifest)

    text = (REPO_ROOT / "ml/configs/fruit.toml").read_text(encoding="utf-8")
    for key, value in _TINY.items():
        toml_value = "[" + ", ".join(f'"{v}"' for v in value) + "]" if isinstance(value, tuple) else value
        text = re.sub(rf"(?m)^{key} = .*$", f"{key} = {toml_value}", text)
    config = root / "tiny.toml"
    config.write_text(text, encoding="utf-8")
    cfg = load_config(config)

    run = root / "runs" / "fruit" / "r1"
    train(cfg, rows, labels_in(rows), cfg.backbones[0], run, pretrained=False, device="cpu")
    experiments = root / "experiments.md"
    shutil.copy(REPO_ROOT / "ml/experiments.md", experiments)
    code = main(["evaluate", "--config", str(config), "--manifest", str(manifest),
                 "--run", str(run), "--experiments", str(experiments)])
    assert code == 0
    return SimpleNamespace(cfg=cfg, config=config, manifest=manifest, rows=rows, run=run,
                           experiments=experiments)


@pytest.fixture
def trained_run(tmp_path, tiny_cfg, _trained_run_template):
    """A fresh copy of a tiny trained + evaluated fruit run under tmp_path.

    Fields: cfg, config (toml path), manifest (csv path), rows (ManifestRows), run_dir
    (best.pt, calibration.json, metrics.json, ...), sources (all sources cleared for shipping),
    experiments (a copy of the log with this run's row), labels (checkpoint order).
    """
    t = _trained_run_template
    assert t.cfg == tiny_cfg
    run_dir = tmp_path / "runs" / "fruit" / "r1"
    shutil.copytree(t.run, run_dir)
    experiments = tmp_path / "experiments.md"
    shutil.copy(t.experiments, experiments)
    sources = write_sources(tmp_path / "sources.toml", {"lab-a": True, "lab-b": True})
    return SimpleNamespace(
        cfg=t.cfg,
        config=t.config,
        manifest=t.manifest,
        rows=t.rows,
        run_dir=run_dir,
        sources=sources,
        experiments=experiments,
        labels=sorted(RUN_LABELS),
    )
