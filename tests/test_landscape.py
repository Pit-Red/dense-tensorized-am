"""Landscape metrics: fixed points and spurious minima."""

import numpy as np
import pytest

from src.dynamics.asynchronous import run_async
from src.dynamics.base import DynamicsResult
from src.energy.dense_am import DenseAM
from src.energy.hopfield import Hopfield
from src.energy.separation import Polynomial
from src.metrics.landscape import (fixed_point_fraction, is_fixed_point,
                                   spurious_minima)
from src.patterns import get_patterns


@pytest.fixture
def letters():
    return get_patterns("letters")


def test_stored_patterns_are_fixed_points(letters):
    model = Hopfield(letters)
    for pattern in letters:
        assert is_fixed_point(model, pattern)


def test_a_corrupted_state_is_not_a_fixed_point(letters):
    state = letters[0].copy()
    state[:8] *= -1
    assert not is_fixed_point(Hopfield(letters), state)


def test_fixed_point_fraction_is_one_for_well_stored_patterns(letters):
    assert fixed_point_fraction(Hopfield(letters), letters) == pytest.approx(1.0)


def test_mirror_states_are_not_counted_as_spurious(letters):
    """-sigma has the same energy as sigma for even separation order, so it is
    a stored memory seen from the other side, not a spurious attractor."""
    model = DenseAM(letters, Polynomial(order=2))

    def always_lands_on_the_mirror(model, sigma0, *, max_sweeps, rng):
        return DynamicsResult(state=-letters[0].copy(), energies=[0.0],
                              n_sweeps=1, converged=True)

    out = spurious_minima(model, letters, always_lands_on_the_mirror,
                          n_starts=5, max_sweeps=20,
                          rng=np.random.default_rng(0))
    assert out["n_spurious"] == 0
    assert out["n_starts"] == 5


def test_a_novel_attractor_is_counted_once(letters):
    """Distinct spurious states are counted; repeats of one are not."""
    model = DenseAM(letters, Polynomial(order=2))
    novel = letters[0].copy()
    novel[:9] *= -1          # neither a stored pattern nor a mirror

    def always_lands_on_the_same_novel_state(model, sigma0, *, max_sweeps, rng):
        return DynamicsResult(state=novel.copy(), energies=[0.0],
                              n_sweeps=1, converged=True)

    out = spurious_minima(model, letters, always_lands_on_the_same_novel_state,
                          n_starts=4, max_sweeps=20,
                          rng=np.random.default_rng(0))
    assert out["n_spurious"] == 1
    assert len(out["spurious_energies"]) == 1


def test_overloaded_memory_has_spurious_minima():
    """Well past the 0.138 D capacity [Amit et al. 1985], random starts land elsewhere."""
    patterns = get_patterns("random", n_patterns=20, n_neurons=32, seed=0)
    out = spurious_minima(Hopfield(patterns), patterns, run_async,
                          n_starts=25, max_sweeps=30,
                          rng=np.random.default_rng(1))
    assert out["n_spurious"] > 0
    assert len(out["spurious_energies"]) == out["n_spurious"]


def test_result_keys_are_stable(letters):
    out = spurious_minima(Hopfield(letters), letters, run_async, n_starts=5,
                          max_sweeps=20, rng=np.random.default_rng(2))
    assert set(out) == {"n_spurious", "spurious_energies", "n_starts",
                        "n_unconverged"}


def test_non_converged_runs_are_not_counted_as_minima():
    """With too few sweeps nothing settles, so nothing is a minimum."""
    patterns = get_patterns("random", n_patterns=20, n_neurons=32, seed=0)
    out = spurious_minima(Hopfield(patterns), patterns, run_async,
                          n_starts=30, max_sweeps=1,
                          rng=np.random.default_rng(1))
    assert out["n_spurious"] == 0
    assert out["n_unconverged"] == 30
