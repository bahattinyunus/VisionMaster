"""Validation tests for all VisionMaster Jupyter notebooks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"


def _discover_notebooks() -> list[Path]:
    if not NOTEBOOKS_DIR.is_dir():
        return []
    return sorted(NOTEBOOKS_DIR.rglob("*.ipynb"))


def _strip_ipython_magics(source: str) -> str:
    """Filter out IPython line/cell magic and shell escape lines before AST compilation."""
    lines = []
    for line in source.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("%") or stripped.startswith("!"):
            continue
        lines.append(line)
    return "\n".join(lines)


def test_minimum_notebook_inventory() -> None:
    notebooks = _discover_notebooks()
    assert len(notebooks) >= 19, (
        f"Expected at least 19 notebooks under {NOTEBOOKS_DIR}, found {len(notebooks)}"
    )
    rel_paths = [str(p.relative_to(NOTEBOOKS_DIR)).replace("\\", "/") for p in notebooks]
    for required_dir in (
        "00_camera_technology",
        "06_3d_vision_and_tracking",
        "07_metrics_and_evaluation",
    ):
        assert any(required_dir in rel for rel in rel_paths), (
            f"Missing {required_dir} notebook(s) in: {rel_paths}"
        )


@pytest.mark.parametrize(
    "notebook_path",
    _discover_notebooks(),
    ids=lambda p: str(p.relative_to(NOTEBOOKS_DIR)).replace("\\", "/"),
)
def test_notebook_structure_and_python_syntax(notebook_path: Path) -> None:
    with notebook_path.open("r", encoding="utf-8") as fh:
        nb = json.load(fh)

    assert isinstance(nb, dict), f"{notebook_path} must contain a JSON object"
    assert nb.get("nbformat", 0) >= 4, f"{notebook_path} has nbformat < 4"

    cells = nb.get("cells")
    assert isinstance(cells, list) and len(cells) > 0, (
        f"{notebook_path} must contain non-empty cells"
    )

    code_cells = [c for c in cells if c.get("cell_type") == "code"]
    assert len(code_cells) > 0, f"{notebook_path} must have at least one code cell"

    for idx, cell in enumerate(code_cells):
        raw_source = cell.get("source", "")
        if isinstance(raw_source, list):
            source = "".join(raw_source)
        else:
            source = str(raw_source)

        cleaned = _strip_ipython_magics(source)
        if not cleaned.strip():
            continue

        compile(cleaned, f"{notebook_path.name}#cell_{idx}", "exec")
