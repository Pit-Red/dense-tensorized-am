"""One contract for every dynamics: the Dynamics abstract class."""

import numpy as np
import pytest

from src.dynamics import (BatchResult, Dynamics, DynamicsResult, descend,
                          get_dynamics, run_async, run_glauber, run_local,
                          run_sync)
from src.energy.separation import Exponential
from src.energy.tensorized.energy_mps import EnergyMPS
from src.patterns import get_patterns

MODES = ("async", "sync", "local", "glauber", "descent")


def random(n, d, seed):
    return get_patterns("random", n_patterns=n, n_neurons=d, seed=seed)


@pytest.fixture(scope="module")
def model():
    """EnergyMPS provides field, local_sweep, batch_sweep and
    delta_log_energy, so it can drive every mode."""
    return EnergyMPS(random(5, 16, seed=1), Exponential(beta=0.5))


def test_every_dynamics_is_a_dynamics():
    for dynamics in (run_async, run_sync, run_local, run_glauber, descend):
        assert isinstance(dynamics, Dynamics)


def test_the_abstract_class_cannot_be_used_directly():
    with pytest.raises(TypeError):
        Dynamics()

    class Incomplete(Dynamics):
        name = "incomplete"

    with pytest.raises(TypeError):
        Incomplete()


@pytest.mark.parametrize("mode", MODES)
def test_every_mode_takes_one_state_and_returns_a_result(model, mode):
    dynamics = get_dynamics(mode)
    start = random(1, 16, seed=2)[0]
    result = dynamics(model, start, max_sweeps=10,
                      rng=np.random.default_rng(0))
    assert isinstance(result, DynamicsResult)
    assert result.state.shape == (16,)
    assert len(result.energies) == result.n_sweeps >= 1
    np.testing.assert_array_equal(start, random(1, 16, seed=2)[0])


@pytest.mark.parametrize("mode", MODES)
def test_every_mode_runs_a_batch(model, mode):
    """run_batch is the per-state run, row by row, on one shared rng."""
    dynamics = get_dynamics(mode)
    starts = random(6, 16, seed=3)
    batch = dynamics.run_batch(model, starts, max_sweeps=10,
                               rng=np.random.default_rng(4))
    assert isinstance(batch, BatchResult)
    assert batch.states.shape == (6, 16)
    assert batch.converged.shape == batch.n_sweeps.shape == (6,)
    rng = np.random.default_rng(4)
    for i, start in enumerate(starts):
        one = dynamics(model, start, max_sweeps=10, rng=rng)
        np.testing.assert_array_equal(batch.states[i], one.state)
        assert batch.n_sweeps[i] == one.n_sweeps
        assert batch.converged[i] == (one.converged and not one.cycle_detected)


def test_get_dynamics_knows_descent():
    assert get_dynamics("descent") is descend
    with pytest.raises(ValueError, match="takes no options"):
        get_dynamics("descent", temperature=1.0)


def test_descent_one_state_is_a_row_of_the_batch(model):
    starts = random(4, 16, seed=5)
    batch = descend.run_batch(model, starts, max_sweeps=20)
    for i, start in enumerate(starts):
        one = descend(model, start, max_sweeps=20)
        np.testing.assert_array_equal(one.state, batch.states[i])
        assert one.n_sweeps == batch.n_sweeps[i]
        assert one.converged == batch.converged[i]
        assert one.energies[-1] == pytest.approx(model.energy(one.state))


def test_descent_needs_a_batch_sweep():
    from src.energy.hopfield import Hopfield
    with pytest.raises(TypeError, match="batch_sweep"):
        descend(Hopfield(random(3, 9, seed=0)), random(1, 9, seed=1)[0])


def test_options_are_bound_into_a_new_dynamics(model):
    """get_dynamics binds glauber's schedule; the result is still a
    Dynamics, so it can run a batch too."""
    cold = get_dynamics("glauber", temperature=1e-6)
    assert isinstance(cold, Dynamics) and cold is not run_glauber
    assert cold.options == {"temperature": 1e-6}
    assert run_glauber.options == {}
    start = random(1, 16, seed=6)[0]
    bound = cold(model, start, max_sweeps=10, rng=np.random.default_rng(1))
    direct = run_glauber(model, start, max_sweeps=10, temperature=1e-6,
                         rng=np.random.default_rng(1))
    np.testing.assert_array_equal(bound.state, direct.state)


def test_a_random_rule_refuses_to_run_without_an_rng(model):
    for dynamics in (run_async, run_glauber):
        with pytest.raises(TypeError, match="rng"):
            dynamics(model, random(1, 16, seed=7)[0], max_sweeps=3)
