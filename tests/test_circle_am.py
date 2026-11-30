"""The circle energy: a continuous extension of the exponential DenseAM."""

import numpy as np
import pytest

from src.dynamics.descent import descend
from src.energy.circle_am import CircleAM, angles
from src.energy.dense_am import DenseAM
from src.energy.separation import Exponential


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def test_angles_put_the_spins_on_the_basis_vectors():
    theta = angles(np.array([1.0, -1.0, 0.0]))
    np.testing.assert_allclose(theta, [0.0, np.pi / 2, np.pi / 4])


def test_binary_states_reproduce_the_dense_am_energy(rng):
    patterns = rng.choice([-1.0, 1.0], size=(7, 12))
    states = rng.choice([-1.0, 1.0], size=(5, 12))
    beta = 0.4
    dense = DenseAM(patterns, Exponential(beta=beta))
    circle = CircleAM(patterns, beta)
    for s, log_psi in zip(states, circle.log_psi(states)):
        np.testing.assert_allclose(-np.exp(log_psi) / beta, dense.energy(s),
                                   rtol=1e-12)


def test_grey_patterns_at_binary_states_are_exp_of_the_overlap(rng):
    patterns = rng.uniform(-1, 1, size=(6, 10))
    states = rng.choice([-1.0, 1.0], size=(4, 10))
    beta = 0.7
    expected = np.log(np.exp(beta * states @ patterns.T).sum(axis=1))
    np.testing.assert_allclose(CircleAM(patterns, beta).log_psi(states),
                               expected, rtol=1e-12)


def test_one_pixel_update_is_the_exact_maximum(rng):
    patterns = rng.uniform(-1, 1, size=(5, 8))
    state = rng.uniform(-1, 1, size=(1, 8))
    model = CircleAM(patterns, 0.9)
    updated, _ = model.batch_sweep(state, order=[3])
    best = model.log_psi(updated)[0]
    for s3 in np.linspace(-1, 1, 401):
        trial = state.copy()
        trial[0, 3] = s3
        assert model.log_psi(trial)[0] <= best + 1e-12
    np.testing.assert_array_equal(np.delete(updated, 3), np.delete(state, 3))


def test_descent_never_lowers_psi_and_converges(rng):
    patterns = rng.choice([-1.0, 1.0], size=(10, 16))
    starts = rng.uniform(-1, 1, size=(6, 16))
    model = CircleAM(patterns, 0.5)
    states, previous = starts, model.log_psi(starts)
    for _ in range(10):
        states, _ = model.batch_sweep(states)
        current = model.log_psi(states)
        assert np.all(current >= previous - 1e-12)
        previous = current
    converged = descend.run_batch(model, starts, max_sweeps=200).converged
    assert converged.all()


def test_a_lone_pattern_relaxes_to_the_closed_form_contrast():
    # With K = 1 every pixel decouples: tan(theta) = exp(-2 beta x).
    x = np.array([[1.0, -1.0, 0.5, -0.3]])
    beta = 0.8
    states, _ = CircleAM(x, beta).batch_sweep(np.zeros((1, 4)))
    theta = np.arctan(np.exp(-2 * beta * x[0]))
    np.testing.assert_allclose(states[0], 1 - 4 * theta / np.pi, rtol=1e-12)


def test_rejects_values_outside_the_unit_interval():
    with pytest.raises(ValueError):
        CircleAM(np.array([[1.5, 0.0]]), 1.0)


from src.energy.circle_am import best_angle, circle_feature_map
from src.metrics.generalisation import memory_weights


def test_feature_map_is_one_hot_at_the_corners():
    phi = circle_feature_map(np.array([1.0, -1.0, 0.0]))
    np.testing.assert_allclose(phi, [[1, 0], [0, 1],
                                     [2 ** -0.5, 2 ** -0.5]], atol=1e-15)


def test_best_angle_interior_and_truncated_endpoints():
    a = np.array([2.0, 1.0, -1.0, 1.0, -2.0, 1.0])
    b = np.array([1.0, 2.0, 1.0, -1.0, -1.0, 1.0])
    theta = best_angle(a, b)
    np.testing.assert_allclose(theta[:2], np.arctan2(b[:2], a[:2]))
    np.testing.assert_allclose(theta[2:5], [np.pi / 2, 0.0, np.pi / 2])
    assert theta[5] == pytest.approx(np.pi / 4)


def test_energy_matches_dense_am_at_binary_states(rng):
    patterns = rng.choice([-1.0, 1.0], size=(6, 10))
    s = rng.choice([-1.0, 1.0], size=10)
    np.testing.assert_allclose(CircleAM(patterns, 0.3).energy(s),
                               DenseAM(patterns, Exponential(0.3)).energy(s),
                               rtol=1e-12)


def test_memory_log_weights_give_dense_am_weights_at_binary_states(rng):
    patterns = rng.choice([-1.0, 1.0], size=(6, 10))
    states = rng.choice([-1.0, 1.0], size=(3, 10))
    log_w = CircleAM(patterns, 0.6).memory_log_weights(states)
    np.testing.assert_allclose(
        memory_weights(patterns, Exponential(0.6), states, log_weights=log_w),
        memory_weights(patterns, Exponential(0.6), states), atol=1e-12)


def test_default_tolerance_is_the_prototypes():
    assert CircleAM(np.ones((1, 3)), 1.0).tol == 1e-6


def test_memory_terms_are_built_in_bounded_chunks(rng, monkeypatch):
    # (n, K, D) at once is 100 GB for 2000 samples, K = 8000, D = 784.
    import src.energy.circle_am as circle_am
    patterns = rng.uniform(-1, 1, size=(9, 11))
    states = rng.uniform(-1, 1, size=(13, 11))
    expected = CircleAM(patterns, 0.3).memory_log_weights(states)
    sizes = []
    factor = circle_am._log_factor

    def recorded(theta, x, beta):
        out = factor(theta, x, beta)
        sizes.append(out.size)
        return out

    monkeypatch.setattr(circle_am, "MAX_ELEMENTS", 3 * 9 * 11)
    monkeypatch.setattr(circle_am, "_log_factor", recorded)
    np.testing.assert_allclose(
        CircleAM(patterns, 0.3).memory_log_weights(states), expected,
        rtol=1e-12)
    assert max(sizes) <= 3 * 9 * 11
