"""Fixtures loading the untouched prototype scripts as ground truth."""

import importlib.util
from pathlib import Path

import pytest

REFERENCES = Path(__file__).parent.parent / "references"


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, REFERENCES / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def hopfield_prototype():
    """The original hopfield.py, loaded by path."""
    return _load("hopfield_prototype", "hopfield_prototype.py")


@pytest.fixture(scope="session")
def denseam_prototype():
    """The original denseam.py, loaded by path."""
    return _load("denseam_prototype", "denseam_prototype.py")
