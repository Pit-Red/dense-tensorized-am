"""The project imports and the prototypes load."""

import numpy as np


def test_src_package_imports():
    import src  # noqa: F401


def test_hopfield_prototype_loads(hopfield_prototype):
    assert hopfield_prototype.N == 25
    assert set(hopfield_prototype.PATTERNS) == {"T", "L", "X"}


def test_denseam_prototype_loads(denseam_prototype):
    spins = denseam_prototype.to_spins(denseam_prototype.PATTERNS["T"])
    assert spins.shape == (25,)
    assert set(np.unique(spins)) <= {-1.0, 1.0}
