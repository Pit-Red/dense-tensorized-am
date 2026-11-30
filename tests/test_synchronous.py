"""Synchronous (parallel) updates: fixed points or period-2 cycles [Little 1974, Goles et al. 1985]."""

import numpy as np
import pytest

from src.dynamics.base import get_dynamics
from src.dynamics.synchronous import run_sync
from src.energy.base import EnergyModel
from src.energy.hopfield import Hopfield
from src.patterns import corrupt, get_patterns


@pytest.fixture
def letters():
    return get_patterns("letters")


class TwoCycle(EnergyModel):
    """A toy model whose parallel dynamics flip every spin each step.

    field(sigma) = -sigma, so sign(field) = -sigma: the state alternates
    between sigma and -sigma forever. Exactly the period-2 orbit that
    parallel updates admit [Goles et al. 1985].
    """

    def __init__(self, n_neurons=4):
        self.n_neurons = n_neurons

    def energy(self, sigma):
        return 0.0

    def field(self, sigma, i=None):
        sigma = self._check_state(sigma)
        return -sigma if i is None else float(-sigma[i])

    def num_parameters(self):
        return 0


def test_a_stored_pattern_is_a_fixed_point(letters):
    out = run_sync(Hopfield(letters), letters[0], max_sweeps=5)
    np.testing.assert_array_equal(out.state, letters[0])
    assert out.converged
    assert not out.cycle_detected


def test_recovers_a_corrupted_cue(letters):
    rng = np.random.default_rng(0)
    cue = corrupt(letters[1], n_flips=5, rng=rng)
    out = run_sync(Hopfield(letters), cue, max_sweeps=20)
    np.testing.assert_array_equal(out.state, letters[1])


def test_detects_a_period_two_cycle():
    model = TwoCycle(n_neurons=4)
    start = np.array([1.0, -1.0, 1.0, -1.0])
    out = run_sync(model, start, max_sweeps=20)
    assert out.cycle_detected
    assert not out.converged
    assert out.n_sweeps < 20, "should stop as soon as the cycle is recognised"


def test_does_not_mutate_the_initial_state(letters):
    cue = corrupt(letters[2], n_flips=7, rng=np.random.default_rng(1))
    original = cue.copy()
    run_sync(Hopfield(letters), cue, max_sweeps=20)
    np.testing.assert_array_equal(cue, original)


def test_accepts_and_ignores_an_rng(letters):
    """Both dynamics modes share one call signature."""
    out = run_sync(Hopfield(letters), letters[0], max_sweeps=5,
                   rng=np.random.default_rng(2))
    assert out.converged


def test_registry_returns_both_modes(letters):
    assert get_dynamics("sync") is run_sync
    with pytest.raises(ValueError, match="Unknown dynamics mode"):
        get_dynamics("quantum")
