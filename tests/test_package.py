"""Every module in the package is valid Python, and the entry points import (the Docker build runs `parallax --help`)."""

import ast
import importlib
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parent.parent / "src" / "parallax"


@pytest.mark.parametrize("path", sorted(SRC.rglob("*.py")), ids=lambda p: str(p.relative_to(SRC)))
def test_module_parses(path):
    ast.parse(path.read_text(), filename=str(path))


@pytest.mark.parametrize("module", ["parallax.cli", "parallax.main", "parallax.api.app"])
def test_entry_points_import(module):
    importlib.import_module(module)
