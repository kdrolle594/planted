import dataclasses

import pytest
import torch

from planted_ml.manifest import ManifestRow
from planted_ml.model import create_model
from planted_ml.train import load_checkpoint, train

BACKBONE = "mobilenetv3_small_050"
LEARNER = "resnet10t"
COLORS = {"red": (220, 20, 20), "blue": (20, 20, 220)}


@pytest.fixture
def color_rows(tmp_path, make_image):
    """8 images per class: 6 train, 2 val, plus one test row that train() must ignore."""
    rows = []
    for label, color in COLORS.items():
        for i in range(8):
            split = "train" if i < 6 else "val"
            path = make_image(tmp_path / "img" / label / f"{i}.jpg", size=(40, 40), color=color)
            rows.append(
                ManifestRow(
                    path=str(path),
                    label=label,
                    source=f"src-{label}",
                    role="lab",
                    group=f"{label}-{i}",
                    split=split,
                    sha1=f"{label}{i}",
                )
            )
    test_path = make_image(tmp_path / "img" / "test.jpg", size=(40, 40), color=(0, 200, 0))
    rows.append(
        ManifestRow(
            path=str(test_path),
            label="red",
            source="src-test-only",
            role="yard",
            group="t",
            split="test",
            sha1="t",
        )
    )
    return rows


LABELS = ["red", "blue"]


def _train(cfg, rows, run_dir, **kw):
    return train(cfg, rows, LABELS, BACKBONE, run_dir, pretrained=False, device="cpu", **kw)


def test_create_model_output_shape():
    model = create_model(BACKBONE, num_classes=3, pretrained=False).eval()
    with torch.no_grad():
        out = model(torch.zeros(1, 3, 32, 32))
    assert tuple(out.shape) == (1, 3)


def test_learns_two_colors(tmp_path, tiny_cfg, color_rows, capsys):
    # A randomly initialised mobilenetv3 at 32px is BatchNorm-unstable on solid colours
    # (it fails this even in a bare loop); resnet10t is as small and learns it reliably.
    # Real runs use pretrained weights, where the problem does not arise.
    cfg = dataclasses.replace(tiny_cfg, epochs=8)
    best = train(cfg, color_rows, LABELS, LEARNER, tmp_path / "run", pretrained=False, device="cpu")
    assert best == tmp_path / "run" / "best.pt"
    assert best.exists()
    _, meta = load_checkpoint(best)
    assert meta["best_val_top1"] == 1.0
    out = capsys.readouterr().out
    assert "epoch 1/8  train loss " in out
    assert "epoch 8/8" in out


def test_resume_matches_uninterrupted(tmp_path, tiny_cfg, color_rows):
    run_a = tmp_path / "a"
    run_b = tmp_path / "b"
    _train(tiny_cfg, color_rows, run_a)
    _train(tiny_cfg, color_rows, run_b, max_epochs=1)
    assert torch.load(run_b / "last.pt", weights_only=False)["epoch"] == 1
    _train(tiny_cfg, color_rows, run_b)

    a = torch.load(run_a / "last.pt", weights_only=False)
    b = torch.load(run_b / "last.pt", weights_only=False)
    assert b["epoch"] == 2
    assert a["model_state"].keys() == b["model_state"].keys()
    for key, ta in a["model_state"].items():
        assert torch.allclose(ta.float(), b["model_state"][key].float(), atol=1e-6), key
    assert not (run_b / "last.pt.tmp").exists()


def test_finished_run_returns_best_without_training(tmp_path, tiny_cfg, color_rows, capsys):
    run = tmp_path / "run"
    _train(tiny_cfg, color_rows, run)
    capsys.readouterr()
    assert _train(tiny_cfg, color_rows, run) == run / "best.pt"
    assert "epoch" not in capsys.readouterr().out


def test_resume_refuses_other_labels(tmp_path, tiny_cfg, color_rows, make_image):
    run = tmp_path / "run"
    _train(tiny_cfg, color_rows, run, max_epochs=1)
    green = []
    for i, split in enumerate(["train", "train", "val"]):
        path = make_image(tmp_path / "img" / "green" / f"{i}.jpg", size=(40, 40), color=(0, 200, 0))
        green.append(ManifestRow(str(path), "green", "s", "lab", f"g{i}", split, f"g{i}"))
    with pytest.raises(ValueError, match="labels"):
        train(
            tiny_cfg, color_rows + green, LABELS + ["green"], BACKBONE, run,
            pretrained=False, device="cpu",
        )


def test_resume_refuses_other_backbone(tmp_path, tiny_cfg, color_rows):
    run = tmp_path / "run"
    _train(tiny_cfg, color_rows, run, max_epochs=1)
    with pytest.raises(ValueError, match="backbone"):
        train(tiny_cfg, color_rows, LABELS, "mobilenetv3_small_075", run, pretrained=False, device="cpu")


def test_no_val_rows_rejected(tmp_path, tiny_cfg, color_rows):
    rows = [r for r in color_rows if r.split != "val"]
    with pytest.raises(ValueError, match="val"):
        _train(tiny_cfg, rows, tmp_path / "run")


def test_checkpoint_carries_labels_and_sources(tmp_path, tiny_cfg, color_rows):
    best = _train(tiny_cfg, color_rows, tmp_path / "run")
    model, meta = load_checkpoint(best)
    assert not model.training
    assert meta["labels"] == LABELS
    assert meta["backbone"] == BACKBONE
    assert meta["config_name"] == "fruit"
    assert meta["input_size"] == 32
    assert meta["sources"] == ["src-blue", "src-red"]
    for key in ("model_state", "optimizer_state", "scheduler_state", "rng_state", "epoch"):
        assert key in meta
    with torch.no_grad():
        assert tuple(model(torch.zeros(1, 3, 32, 32)).shape) == (1, 2)


def test_resume_refuses_a_changed_manifest_unless_allowed(tmp_path, tiny_cfg, color_rows):
    run = tmp_path / "run"
    _train(tiny_cfg, color_rows, run, max_epochs=1, manifest_sha256="aaa")
    assert torch.load(run / "last.pt", weights_only=False)["manifest_sha256"] == "aaa"
    with pytest.raises(ValueError, match="manifest.*--allow-manifest-change"):
        _train(tiny_cfg, color_rows, run, manifest_sha256="bbb")
    assert torch.load(run / "last.pt", weights_only=False)["epoch"] == 1  # nothing trained
    _train(tiny_cfg, color_rows, run, manifest_sha256="bbb", allow_manifest_change=True)
    last = torch.load(run / "last.pt", weights_only=False)
    assert last["epoch"] == 2 and last["manifest_sha256"] == "bbb"


def test_resume_with_the_same_manifest_or_an_old_checkpoint_is_fine(tmp_path, tiny_cfg, color_rows):
    run = tmp_path / "run"
    _train(tiny_cfg, color_rows, run, max_epochs=1, manifest_sha256="aaa")
    _train(tiny_cfg, color_rows, run, manifest_sha256="aaa")
    assert torch.load(run / "last.pt", weights_only=False)["epoch"] == 2
    old = tmp_path / "old"
    _train(tiny_cfg, color_rows, old, max_epochs=1)  # no sha recorded, as before this check
    _train(tiny_cfg, color_rows, old, manifest_sha256="zzz")
    assert torch.load(old / "last.pt", weights_only=False)["epoch"] == 2


def _tiny_config(tmp_path):
    import re

    from planted_ml.config import REPO_ROOT

    text = (REPO_ROOT / "ml/configs/fruit.toml").read_text(encoding="utf-8")
    for key, value in {"epochs": 2, "batch_size": 4, "input_size": 32}.items():
        text = re.sub(rf"(?m)^{key} = .*$", f"{key} = {value}", text)
    config = tmp_path / "tiny.toml"
    config.write_text(text, encoding="utf-8")
    return config


def test_cli_train_records_manifest_sha_and_refuses_a_changed_one(
    tmp_path, color_rows, capsys, monkeypatch
):
    import hashlib

    import planted_ml.train as train_mod
    from planted_ml.__main__ import main
    from planted_ml.manifest import write_manifest

    config = _tiny_config(tmp_path)
    manifest = tmp_path / "manifest.csv"
    rows = [r for r in color_rows if r.split != "test"]
    write_manifest(rows, manifest)
    run = tmp_path / "run"
    base = ["train", "--config", str(config), "--manifest", str(manifest),
            "--backbone", BACKBONE, "--run", str(run), "--no-pretrained"]
    with monkeypatch.context() as m:  # stop after one epoch, as if Colab disconnected
        m.setattr(train_mod, "train", lambda *a, _t=train_mod.train, **kw: _t(*a, **{**kw, "max_epochs": 1}))
        assert main(base) == 0
    want = hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert torch.load(run / "last.pt", weights_only=False)["manifest_sha256"] == want

    write_manifest(rows[:-1], manifest)  # the manifest was rebuilt
    capsys.readouterr()
    assert main(base) == 1
    err = capsys.readouterr().err
    assert err.startswith("error:") and "--allow-manifest-change" in err
    assert main(base + ["--allow-manifest-change"]) == 0
    assert torch.load(run / "last.pt", weights_only=False)["epoch"] == 2


def test_cli_train_runs_end_to_end(tmp_path, color_rows, capsys):
    import re

    from planted_ml.__main__ import main
    from planted_ml.config import REPO_ROOT
    from planted_ml.manifest import write_manifest

    text = (REPO_ROOT / "ml/configs/fruit.toml").read_text(encoding="utf-8")
    for key, value in {"epochs": 1, "batch_size": 4, "input_size": 32}.items():
        text = re.sub(rf"(?m)^{key} = .*$", f"{key} = {value}", text)
    config = tmp_path / "tiny.toml"
    config.write_text(text, encoding="utf-8")
    manifest = tmp_path / "manifest.csv"
    write_manifest([r for r in color_rows if r.split != "test"], manifest)
    run = tmp_path / "runs" / "fruit" / "r1"

    code = main([
        "train", "--config", str(config), "--manifest", str(manifest),
        "--backbone", BACKBONE, "--run", str(run), "--no-pretrained",
    ])
    assert code == 0
    assert (run / "best.pt").exists()
    _, meta = load_checkpoint(run / "best.pt")
    assert meta["labels"] == ["blue", "red"]  # labels_in sorts
    out = capsys.readouterr().out
    assert "epoch 1/1  train loss " in out
    assert str(run / "best.pt") in out
