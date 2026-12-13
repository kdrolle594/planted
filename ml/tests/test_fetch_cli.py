import subprocess

import pytest

from planted_ml.__main__ import main
from planted_ml.config import REPO_ROOT

CONFIG = REPO_ROOT / "ml" / "configs" / "disease.toml"

ENTRY = """
[[sources]]
id = "{id}"
models = ["disease"]
url = "https://example.com"
license = "CC BY 4.0"
license_quote = "q"
checked_on = "2026-12-06"
ship_ok = true
role = "lab"
fetch = "{fetch}"
"""


def run(tmp_path, entries, monkeypatch):
    sources = tmp_path / "sources.toml"
    sources.write_text("".join(ENTRY.format(id=i, fetch=f) for i, f in entries), encoding="utf-8")
    calls = []

    def fake_run(cmd, **kw):
        calls.append((cmd, kw))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    raw = tmp_path / "raw"
    raw.mkdir(exist_ok=True)
    code = main(["fetch", "--config", str(CONFIG), "--raw", str(raw), "--sources", str(sources)])
    return code, raw, calls


def test_manual_source_is_listed(tmp_path, monkeypatch, capsys):
    code, raw, calls = run(tmp_path, [("tracker", "manual")], monkeypatch)
    out = capsys.readouterr().out
    assert code == 0 and calls == []
    assert "tracker" in out and "manual" in out and str(raw / "tracker") in out


def test_present_source_is_skipped(tmp_path, monkeypatch, capsys):
    (tmp_path / "raw" / "pv").mkdir(parents=True)
    (tmp_path / "raw" / "pv" / "a.jpg").write_bytes(b"x")
    code, raw, calls = run(tmp_path, [("pv", "kaggle:o/d")], monkeypatch)
    assert code == 0 and calls == []
    assert "skip" in capsys.readouterr().out


def test_missing_source_creates_folder_and_runs_command(tmp_path, monkeypatch):
    code, raw, calls = run(tmp_path, [("pv", "url:https://example.com/x.zip")], monkeypatch)
    assert code == 0
    assert (raw / "pv").is_dir()
    assert len(calls) == 1
    cmd, kw = calls[0]
    assert cmd[0] == "curl" and kw.get("check") is True and not kw.get("shell")


def test_failed_command_exits_1(tmp_path, monkeypatch, capsys):
    sources = tmp_path / "sources.toml"
    sources.write_text(ENTRY.format(id="pv", fetch="kaggle:o/d"), encoding="utf-8")

    def boom(cmd, **kw):
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(subprocess, "run", boom)
    raw = tmp_path / "raw"
    raw.mkdir()
    code = main(["fetch", "--config", str(CONFIG), "--raw", str(raw), "--sources", str(sources)])
    assert code == 1
    assert "error:" in capsys.readouterr().err


def _args(tmp_path, fetch):
    sources = tmp_path / "sources.toml"
    sources.write_text(ENTRY.format(id="pv", fetch=fetch), encoding="utf-8")
    raw = tmp_path / "raw"
    raw.mkdir(exist_ok=True)
    return ["fetch", "--config", str(CONFIG), "--raw", str(raw), "--sources", str(sources)], raw


def test_failed_fetch_leaves_no_final_folder_and_is_retried(tmp_path, monkeypatch):
    argv, raw = _args(tmp_path, "url:https://example.com/x.zip")
    calls = []

    def boom(cmd, **kw):
        calls.append(cmd)
        (raw / "pv.partial").mkdir(exist_ok=True)
        (raw / "pv.partial" / "half").write_bytes(b"x")
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(subprocess, "run", boom)
    assert main(argv) == 1
    assert not (raw / "pv").exists()
    assert main(argv) == 1
    assert len(calls) == 2


def test_leftover_partial_is_cleared_and_retried(tmp_path, monkeypatch):
    argv, raw = _args(tmp_path, "url:https://example.com/x.zip")
    (raw / "pv.partial").mkdir()
    (raw / "pv.partial" / "stale").write_bytes(b"x")
    seen = []

    def fake(cmd, **kw):
        seen.append(((raw / "pv.partial").is_dir(), list((raw / "pv.partial").iterdir())))
        (raw / "pv.partial" / "new").write_bytes(b"y")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", fake)
    assert main(argv) == 0
    assert seen == [(True, [])]
    assert (raw / "pv" / "new").exists() and not (raw / "pv" / "stale").exists()


def test_success_promotes_partial_and_command_targets_partial(tmp_path, monkeypatch):
    argv, raw = _args(tmp_path, "kaggle:o/d")
    cmds = []

    def fake(cmd, **kw):
        cmds.append(cmd)
        (raw / "pv.partial").mkdir(exist_ok=True)
        (raw / "pv.partial" / "a.jpg").write_bytes(b"x")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", fake)
    assert main(argv) == 0
    assert str(raw / "pv.partial") in cmds[0]
    assert (raw / "pv" / "a.jpg").exists() and not (raw / "pv.partial").exists()


def test_url_download_is_unpacked_before_promotion(tmp_path, monkeypatch):
    import zipfile

    argv, raw = _args(tmp_path, "url:https://example.com/x.zip")

    def fake(cmd, **kw):
        out = raw / "pv.partial" / "download"
        assert cmd[cmd.index("-o") + 1] == str(out)
        with zipfile.ZipFile(out, "w") as z:
            z.writestr("Dataset/healthy/a.jpg", b"x")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", fake)
    assert main(argv) == 0
    assert (raw / "pv" / "Dataset" / "healthy" / "a.jpg").exists()
    assert not (raw / "pv" / "download").exists() and not (raw / "pv.partial").exists()


def test_git_fetch_runs_sparse_clone_then_drops_git_folder(tmp_path, monkeypatch):
    argv, raw = _args(tmp_path, "git:https://github.com/o/r#raw/color")
    cmds = []

    def fake(cmd, **kw):
        cmds.append(cmd)
        partial = raw / "pv.partial"
        if "clone" in cmd:
            assert cmd[-1] == str(partial)
            (partial / ".git" / "objects").mkdir(parents=True)
            (partial / ".git" / "objects" / "pack").write_bytes(b"x")
        else:
            (partial / "raw" / "color" / "Tomato___healthy").mkdir(parents=True)
            (partial / "raw" / "color" / "Tomato___healthy" / "a.jpg").write_bytes(b"y")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", fake)
    assert main(argv) == 0
    assert [c[:4] for c in cmds] == [["git", "clone", "--depth", "1"],
                                     ["git", "-C", str(raw / "pv.partial"), "sparse-checkout"]]
    assert (raw / "pv" / "raw" / "color" / "Tomato___healthy" / "a.jpg").exists()
    assert not (raw / "pv" / ".git").exists() and not (raw / "pv.partial").exists()


def test_failed_sparse_checkout_leaves_no_final_folder(tmp_path, monkeypatch, capsys):
    argv, raw = _args(tmp_path, "git:https://github.com/o/r#raw/color")

    def fake(cmd, **kw):
        if "sparse-checkout" in cmd:
            raise subprocess.CalledProcessError(1, cmd)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", fake)
    assert main(argv) == 1
    assert "error:" in capsys.readouterr().err
    assert not (raw / "pv").exists()


def test_bad_archive_exits_1_and_leaves_no_final_folder(tmp_path, monkeypatch, capsys):
    argv, raw = _args(tmp_path, "url:https://example.com/x.zip")

    def fake(cmd, **kw):
        (raw / "pv.partial" / "download").write_bytes(b"PK\x03\x04 truncated")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", fake)
    assert main(argv) == 1
    assert "error:" in capsys.readouterr().err
    assert not (raw / "pv").exists()


def test_non_archive_url_download_is_not_promoted(tmp_path, monkeypatch, capsys):
    argv, raw = _args(tmp_path, "url:https://example.com/x.zip")

    def fake(cmd, **kw):
        assert "--fail" in cmd
        (raw / "pv.partial" / "download").write_bytes(b"<html>login page</html>")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", fake)
    assert main(argv) == 1
    assert "not a zip or tar" in capsys.readouterr().err
    assert not (raw / "pv").exists()
