"""PCA plane, energy field and basin helpers of the landscape notebook."""

import numpy as np
import pytest

from src.energy.dense_am import DenseAM
from src.energy.separation import Exponential
from src.energy.tensorized.energy_mps import EnergyMPS
from src.generative.landscape import (basin_counts, class_pull,
                                      descent_path, free_energy, grid,
                                      heldout_gap, mps_free_energy,
                                      nearest_pattern, pca_plane,
                                      plane_states)


def spins(rng, k, d):
    return rng.choice([-1.0, 1.0], size=(k, d))


def test_pca_plane_finds_the_dominant_directions():
    rng = np.random.default_rng(0)
    data = (rng.normal(size=(200, 1)) * 5 * np.eye(6)[0]
            + rng.normal(size=(200, 1)) * 2 * np.eye(6)[3]
            + 0.1 * rng.normal(size=(200, 6)))
    plane = pca_plane(data)
    assert plane.components.shape == (2, 6)
    assert abs(plane.components[0, 0]) > 0.99
    assert abs(plane.components[1, 3]) > 0.99
    assert np.allclose(plane.components @ plane.components.T, np.eye(2))
    assert plane.explained[0] > plane.explained[1] > 0
    coords = plane.project(data)
    assert np.allclose(coords, (data - plane.mean) @ plane.components.T)


def test_pca_plane_orients_each_direction_by_its_largest_entry():
    rng = np.random.default_rng(1)
    data = spins(rng, 60, 12)
    for flipped in (data, -data):
        plane = pca_plane(flipped)
        largest = plane.components[np.arange(2),
                                   np.abs(plane.components).argmax(axis=1)]
        assert np.all(largest < 0)


def test_pca_plane_survives_an_svd_that_does_not_converge(monkeypatch):
    rng = np.random.default_rng(2)
    data = spins(rng, 80, 10)
    expected = pca_plane(data)

    def fail(*args, **kwargs):
        raise np.linalg.LinAlgError("SVD did not converge")

    monkeypatch.setattr(np.linalg, "svd", fail)
    plane = pca_plane(data)
    assert np.allclose(plane.components, expected.components)
    assert np.allclose(plane.explained, expected.explained)
    assert np.allclose(plane.mean, expected.mean)


def test_plane_states_are_signed_back_projections():
    rng = np.random.default_rng(1)
    plane = pca_plane(spins(rng, 30, 9))
    coords = np.array([[0.0, 0.0], [1.5, -2.0]])
    states = plane_states(plane, coords)
    assert set(np.unique(states)) <= {-1.0, 1.0}
    expected = plane.mean + coords @ plane.components
    assert np.array_equal(states, np.where(expected >= 0, 1.0, -1.0))


def test_grid_spans_the_extent_row_major():
    xs, ys, coords = grid((-1.0, 1.0), (0.0, 2.0), 3)
    assert np.allclose(xs, [-1, 0, 1]) and np.allclose(ys, [0, 1, 2])
    assert coords.shape == (9, 2)
    assert np.allclose(coords[1], [0.0, 0.0]) and np.allclose(coords[3], [-1, 1])


def test_free_energy_is_minus_log_psi_over_beta():
    rng = np.random.default_rng(2)
    patterns, states = spins(rng, 5, 8), spins(rng, 4, 8)
    beta = 0.3
    psi = np.exp(beta * states @ patterns.T).sum(axis=1)
    assert np.allclose(free_energy(patterns, beta, states),
                       -np.log(psi) / beta)
    # E = -Psi / beta, so the free energy orders states as the energy does
    energies = [DenseAM(patterns, Exponential(beta=beta)).energy(s)
                for s in states]
    assert np.array_equal(np.argsort(free_energy(patterns, beta, states)),
                          np.argsort(energies))


def test_free_energy_never_overflows():
    patterns = np.ones((3, 2000))
    assert np.allclose(free_energy(patterns, 1.0, patterns[:1]),
                       -2000 - np.log(3))


def test_mps_free_energy_matches_the_dense_one_untruncated():
    rng = np.random.default_rng(3)
    patterns, states = spins(rng, 4, 9), spins(rng, 6, 9)
    beta = 0.4
    model = EnergyMPS(patterns, Exponential(beta=beta), ordering="snake")
    assert np.allclose(mps_free_energy(model, states),
                       free_energy(patterns, beta, states))


def test_nearest_pattern_and_basin_counts():
    patterns = np.array([[1, 1, 1, 1], [-1, -1, -1, -1], [1, -1, 1, -1.0]])
    states = np.array([[1, 1, 1, -1], [-1, -1, 1, -1], [1, 1, 1, 1.0]])
    assert np.array_equal(nearest_pattern(states, patterns), [0, 1, 0])
    assert np.array_equal(basin_counts(states, patterns), [2, 1, 0])


def test_class_pull_is_the_memory_weight_per_class():
    rng = np.random.default_rng(4)
    patterns = spins(rng, 6, 20)
    labels = np.array([0, 0, 1, 2, 2, 2])
    pull = class_pull(patterns, labels, 0.5, patterns[[2, 4]], n_classes=4)
    assert pull.shape == (2, 4) and np.allclose(pull.sum(axis=1), 1.0)
    assert pull[0, 1] > 0.9 and pull[1, 2] > 0.9 and np.all(pull[:, 3] == 0)


def test_descent_path_ends_where_full_sweeps_do():
    rng = np.random.default_rng(5)
    patterns, starts = spins(rng, 5, 16), spins(rng, 7, 16)
    model = DenseAM(patterns, Exponential(beta=0.3))
    order = rng.permutation(16)
    path = descent_path(model, starts, order, segments=4, max_sweeps=10)
    assert np.array_equal(path[0], starts)
    states = starts
    for _ in range(10):
        states, changed = model.batch_sweep(states, order)
        if not changed.any():
            break
    assert np.array_equal(path[-1], states)
    # one snapshot per segment, the last full sweep changing nothing
    assert (len(path) - 1) % 4 == 0
    assert np.array_equal(path[-5], path[-1])


def test_weighted_free_energy_and_class_pull_follow_the_weighted_energy():
    rng = np.random.default_rng(6)
    patterns, states = spins(rng, 6, 20), spins(rng, 4, 20)
    labels = np.array([0, 0, 1, 2, 2, 2])
    log_w = rng.normal(size=6)
    dense = DenseAM(patterns, Exponential(beta=0.3), log_weights=log_w)
    free = free_energy(patterns, 0.3, states, log_weights=log_w)
    for f, state in zip(free, states):
        assert f == pytest.approx(-np.log(-0.3 * dense.energy(state)) / 0.3,
                                  rel=1e-12)
    share = np.exp(0.3 * states @ patterns.T + log_w)
    share /= share.sum(axis=1, keepdims=True)
    pull = class_pull(patterns, labels, 0.3, states, n_classes=3,
                      log_weights=log_w)
    np.testing.assert_allclose(pull, share @ np.eye(3)[labels], rtol=1e-12)


def test_heldout_gap_places_heldout_between_stored_and_noise():
    stored, noise = np.array([-10.0, -10.0, -10.0]), np.array([0.0, 0.0])
    assert heldout_gap(stored, np.array([-10.0, -10.0]), noise) == 0.0
    assert heldout_gap(stored, np.array([0.0]), noise) == 1.0
    assert heldout_gap(stored, np.array([-7.5, -7.5, -2.5]), noise) == 0.25


def test_heldout_gap_ignores_nan_energies():
    gap = heldout_gap(np.array([-4.0, np.nan]), np.array([-2.0, np.nan]),
                      np.array([0.0]))
    assert gap == 0.5
