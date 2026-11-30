"""Improved precision and recall [Kynkäänniemi et al. 2019]."""

import numpy as np
import pytest

from src.metrics.precision_recall import precision_recall


def blobs(centres, n, rng, scale=0.05):
    return np.concatenate([c + scale * rng.standard_normal((n, len(c)))
                           for c in np.asarray(centres, dtype=float)])


def test_the_same_distribution_has_full_precision_and_recall():
    rng = np.random.default_rng(0)
    real = blobs([[0, 0], [5, 5]], 200, rng)
    fake = blobs([[0, 0], [5, 5]], 200, rng)
    p, r = precision_recall(real, fake, k=3)
    assert p > 0.9 and r > 0.9


def test_samples_off_the_data_have_no_precision():
    rng = np.random.default_rng(1)
    p, r = precision_recall(blobs([[0, 0]], 200, rng),
                            blobs([[50, 50]], 200, rng), k=3)
    assert p == 0.0 and r == 0.0


def test_mode_collapse_keeps_precision_and_loses_recall():
    # Every sample is a good digit of one class: precise, but covers half.
    rng = np.random.default_rng(2)
    real = blobs([[0, 0], [5, 5]], 200, rng)
    fake = blobs([[0, 0]], 400, rng)
    p, r = precision_recall(real, fake, k=3)
    assert p > 0.9 and 0.4 < r < 0.6


def test_hamming_space_on_binary_states():
    rng = np.random.default_rng(3)
    proto = rng.choice([-1.0, 1.0], size=(2, 64))
    def copies(n):
        flips = rng.random((n, 64)) < 0.05
        return np.where(flips, -1.0, 1.0) * np.repeat(proto, n // 2, axis=0)
    # In 64 dimensions even two draws of one distribution fall short of 1;
    # what matters is the gap to samples from elsewhere.
    p, r = precision_recall(copies(200), copies(200), k=3, metric="hamming")
    assert p > 0.5 and r > 0.5
    p, _ = precision_recall(copies(200), rng.choice([-1.0, 1.0], (100, 64)),
                            k=3, metric="hamming")
    assert p == 0.0


def test_a_radius_is_the_kth_neighbour_excluding_the_point_itself():
    # Real points on a line at 0, 1, 3: with k = 1 the radii are 1, 1, 2.
    real = np.array([[0.0], [1.0], [3.0]])
    fake = np.array([[2.0], [-1.0], [5.5]])
    # 2.0 is within 1 of 1.0 and within 2 of 3.0; -1.0 is within 1 of 0.0;
    # 5.5 is 2.5 from 3.0, beyond its radius 2.
    p, _ = precision_recall(real, fake, k=1)
    assert p == pytest.approx(2 / 3)


def test_k_must_leave_a_neighbour():
    with pytest.raises(ValueError, match="k"):
        precision_recall(np.zeros((3, 2)), np.zeros((5, 2)), k=3)
