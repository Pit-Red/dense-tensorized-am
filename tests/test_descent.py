"""Batched deterministic descent: all samples move together, chain order."""

import numpy as np
import pytest

from src.dynamics.descent import descend
from src.energy.dense_am import DenseAM
from src.energy.separation import Exponential
from src.energy.tensorized.energy_mps import EnergyMPS
from src.metrics.landscape import is_fixed_point
from src.patterns import get_patterns


def random(n, d, seed):
    return get_patterns("random", n_patterns=n, n_neurons=d, seed=seed)


@pytest.mark.parametrize("beta,ordering", [(0.3, "row"), (0.8, "snake"),
                                           (0.5, "snake_column")])
def test_full_rank_mps_descent_is_dense_am_descent(beta, ordering):
    """The oracle: untruncated, the two rules are one rule."""
    patterns = random(6, 16, seed=1)
    mps = EnergyMPS(patterns, Exponential(beta=beta), ordering=ordering)
    dense = DenseAM(patterns, Exponential(beta=beta))
    starts = random(25, 16, seed=2)
    a = descend.run_batch(mps, starts, max_sweeps=20)
    b = descend.run_batch(dense, starts, max_sweeps=20, order=mps.permutation)
    for field in ("states", "converged", "n_sweeps"):
        np.testing.assert_array_equal(getattr(a, field), getattr(b, field))


def test_converged_states_are_fixed_points():
    patterns = random(5, 16, seed=3)
    dense = DenseAM(patterns, Exponential(beta=0.5))
    batch = descend.run_batch(dense, random(20, 16, seed=4), max_sweeps=30)
    states, converged = batch.states, batch.converged
    assert converged.all()
    for state in states:
        assert is_fixed_point(dense, state)


def test_a_fixed_point_is_frozen_after_one_sweep():
    patterns = random(4, 16, seed=5)
    mps = EnergyMPS(patterns, Exponential(beta=2.0))
    batch = descend.run_batch(mps, patterns, max_sweeps=10)
    states, converged, sweeps = batch.states, batch.converged, batch.n_sweeps
    np.testing.assert_array_equal(states, patterns)
    assert converged.all() and np.all(sweeps == 1)


def test_samples_are_independent_of_their_batch():
    patterns = random(6, 16, seed=6)
    mps = EnergyMPS(patterns, Exponential(beta=0.5), construction="variational",
                    cutoff=1e-3, chi_max=4)
    starts = random(10, 16, seed=7)
    together = descend.run_batch(mps, starts, max_sweeps=15).states
    alone = np.array([descend.run_batch(mps, s[None], max_sweeps=15).states[0]
                      for s in starts])
    np.testing.assert_array_equal(together, alone)


def test_a_truncated_train_descends_to_spins():
    patterns = random(12, 16, seed=8)
    mps = EnergyMPS(patterns, Exponential(beta=1.0), construction="variational",
                    bond_dim=2)
    states = descend.run_batch(mps, random(15, 16, seed=9),
                               max_sweeps=20).states
    assert set(np.unique(states)) <= {-1.0, 1.0}


def test_mps_refuses_a_foreign_order():
    mps = EnergyMPS(random(3, 16, seed=10), Exponential(beta=0.5),
                    ordering="snake")
    with pytest.raises(ValueError, match="order"):
        descend.run_batch(mps, random(2, 16, seed=11), max_sweeps=2,
                          order=np.arange(16))


def test_non_positive_amplitudes_lose():
    from src.energy.base import descent_choice
    plus = np.array([-1.0, 2.0, 0.0, 3.0])
    minus = np.array([1.0, -5.0, 0.0, 3.0 + 1e-14])
    np.testing.assert_array_equal(
        descent_choice(plus, minus, log_domain=False), [-1, 1, 1, 1])


@pytest.mark.parametrize("order", [1, 3])
def test_dense_descent_never_goes_uphill_for_odd_polynomials(order):
    from src.energy.separation import Polynomial
    rng = np.random.default_rng(order)
    for _ in range(60):
        patterns = rng.choice([-1.0, 1.0], size=(3, 5))
        model = DenseAM(patterns, Polynomial(order=order))
        start = rng.choice([-1.0, 1.0], size=(1, 5))
        new, _ = model.batch_sweep(start, order=[0])
        flipped = start.copy()
        flipped[0, 0] *= -1
        other = flipped if new[0, 0] == start[0, 0] else start
        assert model.energy(new[0]) <= model.energy(other[0]) + 1e-9


def test_the_oracle_holds_at_full_size_for_moderate_beta():
    """D = 196 at beta = 0.5: float error in log Psi stays ~1e-11.

    At beta = 1 noise-state amplitudes fall ~e^-189 below the train's norm
    and roundoff can flip a decision (see src.dynamics.descent).
    """
    patterns = random(20, 196, seed=12)
    mps = EnergyMPS(patterns, Exponential(beta=0.5), ordering="snake")
    dense = DenseAM(patterns, Exponential(beta=0.5))
    starts = random(30, 196, seed=13)
    a = descend.run_batch(mps, starts, max_sweeps=20)
    b = descend.run_batch(dense, starts, max_sweeps=20, order=mps.permutation)
    np.testing.assert_array_equal(a.states, b.states)
