import re
from pathlib import Path

import nbformat

from planted_ml.config import REPO_ROOT

NL = chr(10)
NB = REPO_ROOT / "ml" / "notebooks" / "train.ipynb"


def load():
    return nbformat.read(NB, 4)


def test_notebook_valid_and_only_calls_cli():
    nb = load()
    nbformat.validate(nb)
    code = [c for c in nb.cells if c.cell_type == "code"]
    assert code
    for c in nb.cells:
        if c.cell_type == "code":
            assert c.outputs == [] and c.execution_count is None
    torch_cells = [c for c in code if re.search(r"\bimport torch\b|\bfrom torch\b", c.source)]
    assert len(torch_cells) == 1 and "cuda.is_available" in torch_cells[0].source
    for c in code:
        assert "import planted_ml" not in c.source and "from planted_ml" not in c.source
    cli = [c for c in code if "planted_ml" in c.source]
    for sub in ("fetch", "manifest", "train", "evaluate", "export"):
        assert any(f"python -m planted_ml {sub}" in c.source for c in cli), sub
    # every code cell has a markdown cell directly above it
    for i, c in enumerate(nb.cells):
        if c.cell_type == "code":
            assert i > 0 and nb.cells[i - 1].cell_type == "markdown"


def code_text():
    lines = []
    for c in load().cells:
        if c.cell_type == "code":
            lines += [l for l in c.source.splitlines() if not l.lstrip().startswith("#")]
            lines = [l.split("  # ")[0] for l in lines]
    return NL.join(lines)


def cell_with(sub):
    nb = load()
    hits = [c.source for c in nb.cells if c.cell_type == "code" and f"planted_ml {sub}" in c.source]
    assert len(hits) == 1
    return NL.join(l for l in hits[0].splitlines() if not l.lstrip().startswith("#"))


def test_notebook_clone_params_and_drive_runs():
    text = code_text()
    assert "https://github.com/kdrolle594/planted" in text
    assert 'BRANCH = "master"' in text
    assert "git clone --depth 1 -b $BRANCH" in text
    assert 'DRIVE = "/content/drive/MyDrive/Planted"' in text
    assert 'RUN_DIR=f"{DRIVE}/runs/{MODEL}/{RUN}"' in text
    assert 'RUNS=f"{DRIVE}/runs/{MODEL}"' in text
    assert 'EXPERIMENTS=f"{DRIVE}/experiments.md"' in text
    for sub in ("train", "evaluate", "export"):
        assert "--run $RUN_DIR" in cell_with(sub), sub
    assert "--out $RUNS/manifest.csv" in cell_with("manifest")
    sample = cell_with("sample-sheet")
    assert "--manifest $RUNS/manifest.csv" in sample and "--out $RUNS/samples" in sample
    nb = load()
    idx = [i for i, c in enumerate(nb.cells) if c.cell_type == "code"]
    order = [next(i for i in idx if f"planted_ml {s}" in nb.cells[i].source)
             for s in ("manifest", "sample-sheet", "train")]
    assert order == sorted(order)
    for sub in ("evaluate", "export"):
        assert "--experiments $EXPERIMENTS" in cell_with(sub), sub
    assert "--ship" not in text
