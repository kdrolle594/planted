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
