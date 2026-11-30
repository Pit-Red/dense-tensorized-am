"""Attractors: collecting minima, their class mixture, and clustering them."""

import itertools

import numpy as np
import pytest

from src.dynamics.base import DynamicsResult
from src.energy.dense_am import DenseAM
from src.energy.separation import Exponential, Polynomial
from src.metrics.attractors import (attractors_from_states,
                                    cluster_label_agreement, cluster_minima,
                                    collect_attractors,
                                    effective_attractors, label_mixture,
                                    silhouette)
from src.patterns import get_patterns


@pytest.fixture
def letters():
    return get_patterns("letters")


def scripted(states, converged=True):
    """A fake dynamics that lands on the given states in turn."""
    cycle = itertools.cycle(states)

    def dynamics(model, sigma0, *, max_sweeps, rng):
        return DynamicsResult(state=next(cycle).copy(), converged=converged)
    return dynamics


def test_kinds_and_basin_counts_are_exact(letters):
    model = DenseAM(letters, Polynomial(order=2))
    novel = letters[0].copy()
    novel[:9] *= -1
    script = [letters[0], novel, -letters[1], novel, letters[0], novel]
    out = collect_attractors(model, letters, scripted(script), n_starts=6,
                             max_sweeps=5, rng=np.random.default_rng(0),
                             mirrors=True)
    np.testing.assert_array_equal(out["states"],
                                  [letters[0], novel, -letters[1]])
    assert list(out["kind"]) == ["memory", "spurious", "mirror"]
    np.testing.assert_array_equal(out["basin_counts"], [2, 3, 1])
    assert out["n_unconverged"] == 0 and out["n_starts"] == 6
    assert out["energies"][0] == pytest.approx(model.energy(letters[0]))


def test_without_mirrors_a_mirror_is_spurious(letters):
    model = DenseAM(letters, Polynomial(order=2))
    out = collect_attractors(model, letters, scripted([-letters[1]]),
                             n_starts=2, max_sweeps=5,
                             rng=np.random.default_rng(0))
    assert list(out["kind"]) == ["spurious"]


def test_all_unconverged_gives_an_empty_collection(letters):
    model = DenseAM(letters, Polynomial(order=2))
    out = collect_attractors(model, letters,
                             scripted([letters[0]], converged=False),
                             n_starts=3, max_sweeps=5,
                             rng=np.random.default_rng(0))
    assert out["states"].shape == (0, letters.shape[1])
    assert len(out["kind"]) == 0 and len(out["energies"]) == 0
    assert out["n_unconverged"] == 3


# --------------------------------------------------------------------------
# label_mixture
# --------------------------------------------------------------------------

def test_label_mixture_rows_are_distributions():
    patterns = get_patterns("random", n_patterns=12, n_neurons=40, seed=0)
    labels = np.arange(12) % 4
    states = get_patterns("random", n_patterns=5, n_neurons=40, seed=1)
    out = label_mixture(patterns, labels, Exponential(beta=0.2), states)
    assert out["q"].shape == (5, 4)
    np.testing.assert_allclose(out["q"].sum(axis=1), 1.0)
    np.testing.assert_array_equal(out["classes"], [0, 1, 2, 3])
    np.testing.assert_allclose(out["purity"], out["q"].max(axis=1))


def test_a_stored_pattern_reads_as_its_own_class_at_high_beta():
    patterns = get_patterns("random", n_patterns=12, n_neurons=100, seed=2)
    labels = np.array([7, 3] * 6)
    out = label_mixture(patterns, labels, Exponential(beta=2.0),
                        patterns[[0, 1]])
    np.testing.assert_array_equal(out["dominant"], [7, 3])
    assert np.all(out["purity"] > 0.999)


def test_a_cross_class_blend_is_impure():
    """Two memories of different classes, equally weighted."""
    sigma = np.ones(40)
    patterns = np.tile(sigma, (2, 1))
    patterns[0, :10] = -1.0
    patterns[1, 10:20] = -1.0
    out = label_mixture(patterns, np.array([0, 1]), Exponential(beta=0.5),
                        sigma)
    np.testing.assert_allclose(out["q"], [[0.5, 0.5]])


# --------------------------------------------------------------------------
# cluster_label_agreement
# --------------------------------------------------------------------------

def test_agreement_matches_the_hand_computed_example():
    """Reference values computed from the contingency table by hand."""
    out = cluster_label_agreement([0, 0, 1, 1, 2, 2], [0, 0, 0, 1, 1, 1])
    assert out["ari"] == pytest.approx(0.24242424242424246)
    assert out["nmi"] == pytest.approx(0.5158037429793888)
    assert out["purity"] == pytest.approx(5 / 6)
    assert out["n_clusters"] == 3 and out["n_classes"] == 2


def test_a_relabelled_partition_agrees_perfectly():
    out = cluster_label_agreement([5, 5, 9, 9, 1], [0, 0, 1, 1, 2])
    assert out["ari"] == pytest.approx(1.0)
    assert out["nmi"] == pytest.approx(1.0)
    assert out["purity"] == pytest.approx(1.0)


def test_independent_labelings_score_about_zero():
    rng = np.random.default_rng(0)
    out = cluster_label_agreement(rng.integers(0, 5, 4000),
                                  rng.integers(0, 5, 4000))
    assert abs(out["ari"]) < 0.01
    assert out["nmi"] < 0.01


def test_empty_input_is_rejected():
    with pytest.raises(ValueError, match="empty"):
        cluster_label_agreement([], [])


def test_unequal_lengths_are_rejected():
    with pytest.raises(ValueError, match="length"):
        cluster_label_agreement([0, 1], [0])


# --------------------------------------------------------------------------
# cluster_minima
# --------------------------------------------------------------------------

def test_silhouette_matches_the_hand_computed_example():
    """Two pairs: within distance 1, between 4. a = 1, b = 4, s = 3/4."""
    dist = np.array([[0, 1, 4, 4], [1, 0, 4, 4],
                     [4, 4, 0, 1], [4, 4, 1, 0]], dtype=float)
    assert silhouette(dist, np.array([0, 0, 1, 1])) == pytest.approx(0.75)


def test_a_singleton_cluster_contributes_zero():
    dist = np.array([[0, 1, 4], [1, 0, 4], [4, 4, 0]], dtype=float)
    # points 0, 1: a = 1, b = 4 -> 0.75 each; point 2 alone -> 0.
    assert silhouette(dist, np.array([0, 0, 1])) == pytest.approx(0.5)


def test_well_separated_clusters_are_found():
    from src.patterns.patterns import cluster_assignments, clustered_patterns
    states = clustered_patterns(40, 64, 3.0, n_clusters=2, seed=5)
    truth = cluster_assignments(40, 2)
    out = cluster_minima(states, k_range=range(2, 8))
    assert out["k"] == 2
    assert cluster_label_agreement(out["labels"], truth)["ari"] == \
        pytest.approx(1.0)
    assert set(out["silhouette"]) <= set(range(2, 8))


def test_fewer_than_three_states_is_one_cluster():
    states = get_patterns("random", n_patterns=2, n_neurons=10, seed=0)
    out = cluster_minima(states)
    np.testing.assert_array_equal(out["labels"], [0, 0])
    assert out["k"] == 1 and out["silhouette"] == {}


def test_no_states_is_no_cluster():
    out = cluster_minima(np.empty((0, 10)))
    assert out["k"] == 0 and len(out["labels"]) == 0


def test_attractors_from_states_matches_collect_attractors(letters):
    model = DenseAM(letters, Polynomial(order=2))
    novel = letters[0].copy()
    novel[:9] *= -1
    script = [letters[0], novel, -letters[1], novel]
    via_dynamics = collect_attractors(model, letters, scripted(script),
                                      n_starts=4, max_sweeps=5,
                                      rng=np.random.default_rng(0),
                                      mirrors=True)
    direct = attractors_from_states(model, letters, np.array(script),
                                    np.ones(4, dtype=bool), mirrors=True)
    for key in ("states", "energies", "basin_counts", "kind"):
        np.testing.assert_array_equal(direct[key], via_dynamics[key])
    assert direct["n_starts"] == 4


def test_silhouette_needs_two_clusters():
    with pytest.raises(ValueError, match="2 clusters"):
        silhouette(np.zeros((3, 3)), np.array([0, 0, 0]))


def test_vectorised_silhouette_matches_the_definition():
    rng = np.random.default_rng(3)
    points = rng.normal(size=(25, 4))
    dist = np.linalg.norm(points[:, None] - points[None], axis=-1)
    labels = rng.integers(0, 4, 25)
    expected = []
    for i in range(25):
        own = labels == labels[i]
        if own.sum() == 1:
            expected.append(0.0)
            continue
        a = dist[i, own].sum() / (own.sum() - 1)
        b = min(dist[i, labels == c].mean()
                for c in np.unique(labels) if c != labels[i])
        expected.append((b - a) / max(a, b))
    assert silhouette(dist, labels) == pytest.approx(np.mean(expected))


from src.metrics.attractors import (attractors_from_states, cluster_minima,
                                    label_mixture)
from src.energy.separation import Exponential


class _Flat:
    """A stand-in model: attractors only read energy()."""
    def energy(self, s):
        return 0.0


def test_continuous_attractors_merge_rounding_noise_and_signed_zero():
    a = np.array([0.25, -0.5, 0.0, 0.75])
    b = a + 1e-9
    c = a.copy()
    c[2] = -0.0
    found = attractors_from_states(_Flat(), np.ones((1, 4)),
                                   np.stack([a, b, c]), np.ones(3, bool),
                                   continuous=True)
    assert len(found["states"]) == 1
    assert found["basin_counts"].tolist() == [3]


def test_memory_tolerance_decides_memory_versus_spurious():
    rng = np.random.default_rng(0)
    patterns = rng.choice([-1.0, 1.0], size=(3, 40))
    faded = 0.4 * patterns[1]
    exact = attractors_from_states(_Flat(), patterns, faded[None, :],
                                   np.ones(1, bool), continuous=True,
                                   tol=1e-12)     # cosine 1 up to roundoff
    assert exact["kind"].tolist() == ["memory"]
    noisy = faded.copy()
    noisy[:2] *= -1                               # 2 of 40 pixels flipped
    strict = attractors_from_states(_Flat(), patterns, noisy[None, :],
                                    np.ones(1, bool), continuous=True,
                                    tol=0.0)
    loose = attractors_from_states(_Flat(), patterns, noisy[None, :],
                                   np.ones(1, bool), continuous=True,
                                   tol=0.06)
    assert strict["kind"].tolist() == ["spurious"]
    assert loose["kind"].tolist() == ["memory"]


def test_binary_attractors_are_unchanged_by_default():
    rng = np.random.default_rng(1)
    patterns = rng.choice([-1.0, 1.0], size=(2, 10))
    states = np.vstack([patterns[0], patterns[0], -patterns[1]])
    found = attractors_from_states(_Flat(), patterns, states,
                                   np.ones(3, bool))
    assert found["kind"].tolist() == ["memory", "spurious"]
    assert found["basin_counts"].tolist() == [2, 1]


def test_continuous_clustering_matches_hamming_on_spins():
    rng = np.random.default_rng(2)
    centres = rng.choice([-1.0, 1.0], size=(3, 30))
    states = np.repeat(centres, 4, axis=0)
    flips = rng.random(states.shape) < 0.05
    states = np.where(flips, -states, states)
    a = cluster_minima(states, k_range=range(2, 6))
    b = cluster_minima(states, k_range=range(2, 6), continuous=True)
    assert a["k"] == b["k"]
    np.testing.assert_array_equal(a["labels"], b["labels"])


def test_continuous_clustering_is_scale_free():
    rng = np.random.default_rng(3)
    centres = rng.choice([-1.0, 1.0], size=(2, 30))
    scales = np.array([0.2, 0.5, 0.9])[:, None]
    states = np.vstack([s * centres[0] for s in scales]
                       + [s * centres[1] for s in scales])
    found = cluster_minima(states, k_range=range(2, 5), continuous=True)
    assert found["k"] == 2
    assert len(set(found["labels"][:3])) == 1


def test_label_mixture_takes_log_weights():
    rng = np.random.default_rng(4)
    patterns = rng.choice([-1.0, 1.0], size=(4, 12))
    labels = np.array([0, 0, 1, 1])
    states = patterns[[0, 3]]
    sep = Exponential(beta=0.5)
    via_weights = label_mixture(patterns, labels, sep, states,
                                log_weights=0.5 * states @ patterns.T)
    plain = label_mixture(patterns, labels, sep, states)
    np.testing.assert_allclose(via_weights["q"], plain["q"], atol=1e-12)


def test_copies_of_one_fixed_point_straddling_the_rounding_grid_merge():
    # Descent stops at ~1e-6 per pixel, so converged copies of one fixed
    # point differ at that scale -- across a 6-decimal rounding boundary.
    a = np.full(50, 0.1234565)
    copies = np.stack([a, a + 4e-7, a - 4e-7])
    found = attractors_from_states(_Flat(), np.ones((1, 50)), copies,
                                   np.ones(3, bool), continuous=True)
    assert len(found["states"]) == 1
    assert found["basin_counts"].tolist() == [3]


def test_distinct_grey_minima_stay_apart():
    a, b = np.full(10, 0.3), np.full(10, 0.3)
    b[0] = 0.31
    found = attractors_from_states(_Flat(), np.ones((1, 10)), np.stack([a, b]),
                                   np.ones(2, bool), continuous=True)
    assert len(found["states"]) == 2


def test_effective_attractors_is_k_for_equal_basins():
    assert effective_attractors(np.array([5, 5, 5, 5])) == pytest.approx(4.0)


def test_one_dominant_basin_counts_as_about_one_attractor():
    # 20 minima found, but 90 of 100 samples in one: far fewer than 20.
    counts = np.array([81] + [1] * 19)
    assert 1.0 < effective_attractors(counts) < 3.0


def test_effective_attractors_ignores_empty_basins_and_needs_one():
    assert effective_attractors(np.array([3, 0, 3])) == pytest.approx(2.0)
    with pytest.raises(ValueError):
        effective_attractors(np.array([0, 0]))
