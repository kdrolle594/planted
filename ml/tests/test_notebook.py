import re
from pathlib import Path

import nbformat

from planted_ml.config import REPO_ROOT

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


def test_notebook_clone_params_and_drive_runs():
    text = "\n".join(c.source for c in load().cells)
    assert "https://github.com/kdrolle594/planted" in text
    assert 'BRANCH = "master"' in text
    assert "git clone --depth 1 -b $BRANCH" in text
    assert "/content/drive/MyDrive/Planted/runs/$MODEL/$RUN" in text
    assert "/content/drive/MyDrive/Planted/experiments.md" in text
    assert "--ship" in text
