"""Asynchronous updates: one neuron at a time, energy never increases."""

import numpy as np
import pytest

from src.dynamics.asynchronous import run_async
from src.dynamics.base import DynamicsResult
from src.energy.base import sign
from src.energy.dense_am import DenseAM
from src.energy.hopfield import Hopfield
from src.energy.separation import Polynomial
from src.patterns import corrupt, get_patterns


@pytest.fixture
def letters():
    return get_patterns("letters")


def test_returns_a_dynamics_result(letters):
    rng = np.random.default_rng(0)
    out = run_async(Hopfield(letters), letters[0], max_sweeps=5, rng=rng)
    assert isinstance(out, DynamicsResult)
    assert out.state.shape == (25,)
    assert set(np.unique(out.state)) <= {-1.0, 1.0}


def test_a_stored_pattern_is_a_fixed_point(letters):
    rng = np.random.default_rng(1)
    for pattern in letters:
        out = run_async(Hopfield(letters), pattern, max_sweeps=5, rng=rng)
        np.testing.assert_array_equal(out.state, pattern)
        assert out.converged
        assert out.n_sweeps == 1  # one sweep with no change


def test_recovers_a_corrupted_cue(letters):
    rng = np.random.default_rng(2)
    cue = corrupt(letters[0], n_flips=6, rng=rng)
    out = run_async(Hopfield(letters), cue, max_sweeps=20, rng=rng)
    np.testing.assert_array_equal(out.state, letters[0])


def test_energy_never_increases_at_order_two(letters):
    """The Lyapunov property of asynchronous updates [Hopfield 1982], exact only at
    polynomial order 2: the f = F' rule implemented here coincides with the
    exact energy-difference rule of [Krotov & Hopfield 2016, Eq. 4] only there."""
    rng = np.random.default_rng(3)
    model = DenseAM(letters, Polynomial(order=2))
    for _ in range(10):
        start = rng.choice([-1.0, 1.0], size=25)
        out = run_async(model, start, max_sweeps=20, rng=rng)
        diffs = np.diff(out.energies)
        assert (diffs <= 1e-9).all(), f"energy increased: {out.energies}"


def test_energy_can_increase_above_order_two(letters):
    """The f = F' rule is not the exact energy-difference rule of [Krotov & Hopfield 2016, Eq. 4].

    Away from order 2 the two differ and a single asynchronous update can
    raise the energy. This test pins that known limitation: it is a property
    of the update rule we implement, not a bug in the implementation.
    """
    model = DenseAM(letters, Polynomial(order=3, rectified=True))
    rng = np.random.default_rng(1)
    raised = 0
    for _ in range(50):
        state = rng.choice([-1.0, 1.0], size=25)
        for i in range(25):
            new = sign(model.field(state, i))
            if new == state[i]:
                continue
            before = model.energy(state)
            flipped = state.copy()
            flipped[i] = new
            if model.energy(flipped) > before + 1e-9:
                raised += 1
    assert raised > 0, "expected the derivative rule to raise the energy somewhere"


def test_does_not_mutate_the_initial_state(letters):
    rng = np.random.default_rng(4)
    cue = corrupt(letters[1], n_flips=8, rng=rng)
    original = cue.copy()
    run_async(Hopfield(letters), cue, max_sweeps=20, rng=rng)
    np.testing.assert_array_equal(cue, original)


def test_reports_non_convergence_when_sweeps_run_out(letters):
    rng = np.random.default_rng(5)
    cue = corrupt(letters[2], n_flips=12, rng=rng)
    out = run_async(Hopfield(letters), cue, max_sweeps=1, rng=rng)
    assert out.n_sweeps == 1
    assert not out.converged


def test_is_reproducible_for_a_given_seed(letters):
    cue = corrupt(letters[0], n_flips=10, rng=np.random.default_rng(6))
    a = run_async(Hopfield(letters), cue, max_sweeps=20,
                  rng=np.random.default_rng(7))
    b = run_async(Hopfield(letters), cue, max_sweeps=20,
                  rng=np.random.default_rng(7))
    np.testing.assert_array_equal(a.state, b.state)
    assert a.energies == b.energies


# -- clamped updates: only the `free` neurons move ----------------------------


def test_clamped_neurons_never_change(letters):
    rng = np.random.default_rng(8)
    cue = rng.choice([-1.0, 1.0], size=25)
    free = np.arange(10, 25)
    out = run_async(Hopfield(letters), cue, max_sweeps=20, rng=rng, free=free)
    np.testing.assert_array_equal(out.state[:10], cue[:10])


def test_free_everything_is_the_unclamped_run(letters):
    cue = corrupt(letters[2], n_flips=8, rng=np.random.default_rng(9))
    a = run_async(Hopfield(letters), cue, max_sweeps=20,
                  rng=np.random.default_rng(10))
    b = run_async(Hopfield(letters), cue, max_sweeps=20,
                  rng=np.random.default_rng(10), free=np.arange(25))
    np.testing.assert_array_equal(a.state, b.state)
    assert a.n_sweeps == b.n_sweeps


def test_nothing_free_converges_at_once(letters):
    cue = corrupt(letters[0], n_flips=8, rng=np.random.default_rng(11))
    out = run_async(Hopfield(letters), cue, max_sweeps=20,
                    rng=np.random.default_rng(12), free=[])
    np.testing.assert_array_equal(out.state, cue)
    assert out.converged and out.n_sweeps == 1


def test_completes_a_pattern_from_an_observed_block(letters):
    """Half the neurons clamped to the target, half random: pattern completion."""
    rng = np.random.default_rng(13)
    target = letters[0]
    cue = target.copy()
    free = np.arange(13, 25)
    cue[free] = rng.choice([-1.0, 1.0], size=free.size)
    out = run_async(DenseAM(letters, Polynomial(order=3)), cue,
                    max_sweeps=20, rng=rng, free=free)
    np.testing.assert_array_equal(out.state, target)


@pytest.mark.parametrize("free", [[25], [-1], [0, 0]])
def test_rejects_bad_free_indices(letters, free):
    with pytest.raises(ValueError):
        run_async(Hopfield(letters), letters[0], max_sweeps=1,
                  rng=np.random.default_rng(0), free=free)
