"""The incremental site-ordered sweep, and its registration as a dynamics mode."""

import numpy as np
import pytest

from src.dynamics.asynchronous import run_async
from src.dynamics.base import get_dynamics
from src.dynamics.local import run_local
from src.energy.base import sign
from src.energy.dense_am import DenseAM
from src.energy.separation import Exponential
from src.energy.tensorized.energy_mps import EnergyMPS
from src.patterns import corrupt, get_patterns


def random_patterns(n_patterns, n_neurons, seed):
    return get_patterns("random", n_patterns=n_patterns,
                        n_neurons=n_neurons, seed=seed)


def test_local_is_registered_and_takes_no_options():
    assert get_dynamics("local") is run_local
    with pytest.raises(ValueError, match="takes no options"):
        get_dynamics("local", temperature=1.0)


def test_an_unknown_mode_names_every_choice():
    with pytest.raises(ValueError, match="local"):
        get_dynamics("annealed")


def test_a_model_without_local_sweep_is_refused():
    """DenseAM has no chain, so there is no incremental sweep to run."""
    patterns = random_patterns(3, 12, seed=0)
    model = DenseAM(patterns, Exponential(beta=0.5))
    with pytest.raises(TypeError, match="local_sweep"):
        run_local(model, patterns[0], max_sweeps=2, rng=np.random.default_rng(0))


def test_it_converges_to_a_fixed_point_of_the_field():
    """Converged means every neuron already sits where its own field wants it."""
    patterns = random_patterns(4, 16, seed=1)
    model = EnergyMPS(patterns, Exponential(beta=0.5))
    cue = corrupt(patterns[0], 5, np.random.default_rng(1))
    result = run_local(model, cue, max_sweeps=20, rng=None)
    assert result.converged
    np.testing.assert_array_equal(sign(model.field(result.state)), result.state)


def test_stored_patterns_are_fixed_points():
    patterns = random_patterns(4, 16, seed=2)
    model = EnergyMPS(patterns, Exponential(beta=0.5))
    for pattern in patterns:
        result = run_local(model, pattern, max_sweeps=5, rng=None)
        np.testing.assert_array_equal(result.state, pattern)
        assert result.n_sweeps == 1 and result.converged


def test_it_agrees_with_run_async_on_a_clean_basin():
    """Different visit order, same descent, same basin.

    Not a step-for-step identity and not claimed as one: run_async draws a
    fresh permutation per sweep while this walks the chain, and on a rugged
    landscape the two can land in different fixed points. On a lightly
    corrupted cue they must not.
    """
    patterns = random_patterns(3, 16, seed=3)
    model = EnergyMPS(patterns, Exponential(beta=0.5))
    cue = corrupt(patterns[0], 3, np.random.default_rng(3))
    a = run_async(model, cue, max_sweeps=20, rng=np.random.default_rng(0))
    b = run_local(model, cue, max_sweeps=20, rng=None)
    np.testing.assert_array_equal(b.state, a.state)


def test_the_energy_never_rises():
    patterns = random_patterns(4, 16, seed=4)
    model = EnergyMPS(patterns, Exponential(beta=0.5))
    cue = corrupt(patterns[0], 7, np.random.default_rng(4))
    energies = np.array(run_local(model, cue, max_sweeps=20, rng=None).energies)
    assert np.all(np.diff(energies) <= 1e-9 * np.abs(energies).max())


def test_it_is_far_cheaper_than_run_async_at_large_d():
    """The reason this module exists, asserted so it cannot silently regress.

    run_async rebuilds the environments per neuron, O(D^2 chi^2) per sweep,
    against O(D chi^2) here. The margin at D = 196 is ~86x; a factor of 10 is
    asserted so the test is not a timing flake.
    """
    import time

    patterns = get_patterns("random", n_patterns=8, n_neurons=196, seed=5)
    model = EnergyMPS(patterns, Exponential(beta=0.5))
    cue = corrupt(patterns[0], 20, np.random.default_rng(5))

    start = time.perf_counter()
    run_async(model, cue, max_sweeps=2, rng=np.random.default_rng(0))
    asynchronous = time.perf_counter() - start

    start = time.perf_counter()
    run_local(model, cue, max_sweeps=2, rng=None)
    incremental = time.perf_counter() - start

    assert incremental * 10 < asynchronous, (
        f"expected a large speedup, got async={asynchronous:.3f}s "
        f"local={incremental:.3f}s")


def test_record_every_snapshots_by_sweep():
    patterns = random_patterns(3, 16, seed=6)
    model = EnergyMPS(patterns, Exponential(beta=0.5))
    cue = corrupt(patterns[0], 6, np.random.default_rng(6))
    result = run_local(model, cue, max_sweeps=20, rng=None, record_every=1)
    assert len(result.states) >= 2
    np.testing.assert_array_equal(result.states[0], cue)
    np.testing.assert_array_equal(result.states[-1], result.state)


def test_it_drives_the_retrieval_metric_like_any_other_mode():
    """The point of the module: usable from a config, through the same helper."""
    from src.metrics.retrieval import evaluate_retrieval

    patterns = random_patterns(4, 16, seed=7)
    model = EnergyMPS(patterns, Exponential(beta=0.5))
    result = evaluate_retrieval(model, patterns, get_dynamics("local"),
                                n_cues=4, n_flips=3, max_sweeps=20,
                                rng=np.random.default_rng(7))
    assert 0.0 <= result["retrieval_rate"] <= 1.0
    assert -1.0 <= result["mean_overlap"] <= 1.0
