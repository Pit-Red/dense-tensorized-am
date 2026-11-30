"""Pattern sources return (K, D) spin matrices."""

import numpy as np
import pytest

from src.patterns.patterns import LETTERS, corrupt, get_patterns, to_spins


def test_to_spins_maps_bits_to_plus_minus_one():
    out = to_spins([1, 0, 1])
    assert out.dtype == np.float64
    np.testing.assert_array_equal(out, [1.0, -1.0, 1.0])


def test_letters_source_shape_and_values():
    patterns = get_patterns("letters")
    assert patterns.shape == (3, 25)
    assert set(np.unique(patterns)) == {-1.0, 1.0}


def test_letters_source_respects_n_patterns():
    assert get_patterns("letters", n_patterns=2).shape == (2, 25)


def test_letters_source_rejects_too_many_patterns():
    with pytest.raises(ValueError, match="only 3"):
        get_patterns("letters", n_patterns=5)


def test_letters_match_the_prototype(denseam_prototype):
    ours = get_patterns("letters")
    theirs = np.array([denseam_prototype.to_spins(v)
                       for v in denseam_prototype.PATTERNS.values()])
    np.testing.assert_array_equal(ours, theirs)


def test_random_source_shape_and_determinism():
    a = get_patterns("random", n_patterns=7, n_neurons=32, seed=3)
    b = get_patterns("random", n_patterns=7, n_neurons=32, seed=3)
    c = get_patterns("random", n_patterns=7, n_neurons=32, seed=4)
    assert a.shape == (7, 32)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_random_source_requires_dimensions():
    with pytest.raises(ValueError, match="n_neurons"):
        get_patterns("random", n_patterns=4)


def test_unknown_source_raises():
    with pytest.raises(ValueError, match="Unknown pattern source"):
        get_patterns("hieroglyphs")


def test_corrupt_flips_exactly_n_spins():
    rng = np.random.default_rng(0)
    pattern = get_patterns("letters")[0]
    noisy = corrupt(pattern, n_flips=6, rng=rng)
    assert int((noisy != pattern).sum()) == 6
    assert noisy is not pattern


def test_corrupt_rejects_too_many_flips():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="n_flips"):
        corrupt(get_patterns("letters")[0], n_flips=99, rng=rng)


def test_clustered_shape_dtype_and_values():
    patterns = get_patterns("clustered", n_patterns=6, n_neurons=16,
                            concentration=1.0, n_clusters=2, seed=0)
    assert patterns.shape == (6, 16)
    assert patterns.dtype == np.float64
    assert set(np.unique(patterns)) <= {-1.0, 1.0}


def test_clustered_at_zero_concentration_is_uncorrelated():
    """q = 0 means keep probability 1/2, i.e. the iid random source.

    The mean pairwise overlap of iid patterns is 0 with standard deviation
    sqrt(D), so over many pairs the mean must sit within a few sqrt(D)/sqrt(n)
    of zero -- nothing like the O(D) a clustered source would give.
    """
    patterns = get_patterns("clustered", n_patterns=40, n_neurons=512,
                            concentration=0.0, n_clusters=1, seed=1)
    gram = patterns @ patterns.T
    off = gram[~np.eye(40, dtype=bool)]
    assert abs(off.mean()) < 4 * np.sqrt(512 / off.size)
    np.testing.assert_allclose(np.diag(gram), 512.0)


def test_clustered_within_cluster_overlap_follows_tanh_squared():
    """E[xi^mu . xi^nu] = D tanh^2(q) inside a cluster."""
    n_neurons, n_seeds = 512, 24
    for concentration in (0.25, 0.5, 1.0, 2.0):
        measured = []
        for seed in range(n_seeds):
            patterns = get_patterns("clustered", n_patterns=2,
                                    n_neurons=n_neurons,
                                    concentration=concentration,
                                    n_clusters=1, seed=seed)
            measured.append(float(patterns[0] @ patterns[1]))
        expected = n_neurons * np.tanh(concentration) ** 2
        # Each overlap has standard deviation sqrt(D(1 - t^4)); the mean of
        # n_seeds of them is sqrt(n_seeds) tighter. 4 sigma.
        t = np.tanh(concentration)
        sigma = np.sqrt(n_neurons * (1 - t ** 4) / n_seeds)
        assert abs(np.mean(measured) - expected) < 4 * sigma


def test_clustered_across_cluster_overlap_stays_near_zero():
    patterns = get_patterns("clustered", n_patterns=2, n_neurons=512,
                            concentration=2.0, n_clusters=2, seed=3)
    # Patterns 0 and 1 sit in different clusters, whose centroids are iid.
    assert abs(float(patterns[0] @ patterns[1])) < 4 * np.sqrt(512)


def test_clustered_overlap_increases_with_concentration():
    def mean_overlap(concentration):
        patterns = get_patterns("clustered", n_patterns=8, n_neurons=256,
                                concentration=concentration, n_clusters=1,
                                seed=4)
        gram = patterns @ patterns.T
        return float(gram[~np.eye(8, dtype=bool)].mean())

    values = [mean_overlap(q) for q in (0.0, 0.5, 1.0, 2.0)]
    assert values == sorted(values)
    assert values[-1] > 0.85 * 256


def test_clustered_is_deterministic_in_the_seed():
    kwargs = dict(n_patterns=5, n_neurons=32, concentration=1.0, n_clusters=2)
    a = get_patterns("clustered", seed=7, **kwargs)
    b = get_patterns("clustered", seed=7, **kwargs)
    c = get_patterns("clustered", seed=8, **kwargs)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_clustered_rejects_a_negative_concentration():
    with pytest.raises(ValueError, match="concentration"):
        get_patterns("clustered", n_patterns=4, n_neurons=8,
                     concentration=-0.5, n_clusters=1)


def test_clustered_requires_the_sizes():
    with pytest.raises(ValueError, match="requires both"):
        get_patterns("clustered", n_patterns=4, concentration=1.0)


def test_clustered_rejects_fewer_than_one_cluster():
    with pytest.raises(ValueError, match="n_clusters"):
        get_patterns("clustered", n_patterns=4, n_neurons=8,
                     concentration=1.0, n_clusters=0)


def test_more_clusters_than_patterns_is_allowed():
    """A K sweep may pass below a fixed n_clusters; surplus centroids go unused."""
    patterns = get_patterns("clustered", n_patterns=2, n_neurons=8,
                            concentration=1.0, n_clusters=5, seed=0)
    assert patterns.shape == (2, 8)


def test_cluster_assignments_are_balanced_and_round_robin():
    from src.patterns.patterns import cluster_assignments

    np.testing.assert_array_equal(cluster_assignments(6, 3), [0, 1, 2, 0, 1, 2])
    counts = np.bincount(cluster_assignments(7, 3), minlength=3)
    assert counts.max() - counts.min() <= 1


def test_cluster_centroids_are_spins_of_the_right_shape():
    from src.patterns.patterns import cluster_centroids

    centroids = cluster_centroids(12, 3, np.random.default_rng(0))
    assert centroids.shape == (3, 12)
    assert set(np.unique(centroids)) <= {-1.0, 1.0}


def test_unknown_source_names_clustered_among_the_choices():
    with pytest.raises(ValueError, match="clustered"):
        get_patterns("nonsense")


def test_clustered_can_return_the_centroids_it_used():
    """The gallery labels a tile 'centroid'; it must be the real one.

    Re-deriving centroids by replaying the seed relies on an undocumented rng
    ordering inside clustered_patterns. Returning them removes the contract
    instead of testing it.
    """
    from src.patterns.patterns import clustered_patterns

    patterns, centroids = clustered_patterns(
        6, 32, concentration=4.0, n_clusters=3, seed=0, return_centroids=True)
    assert patterns.shape == (6, 32)
    assert centroids.shape == (3, 32)
    assert set(np.unique(centroids)) <= {-1.0, 1.0}


def test_returned_centroids_are_the_ones_the_patterns_came_from():
    """At q = 4 the flip probability is 3e-4, so patterns match their centroid.

    Guards against reordering the two rng draws inside clustered_patterns,
    which would otherwise leave the rest of the suite green.
    """
    from src.patterns.patterns import cluster_assignments, clustered_patterns

    patterns, centroids = clustered_patterns(
        6, 512, concentration=4.0, n_clusters=3, seed=0, return_centroids=True)
    assignments = cluster_assignments(6, 3)
    agreement = np.mean(patterns == centroids[assignments])
    assert agreement > 0.99, f"agreement {agreement:.3f} -- wrong centroids"


def test_centroid_agreement_rises_with_concentration():
    """q = 0 gives chance agreement; rising q drives it to 1."""
    from src.patterns.patterns import cluster_assignments, clustered_patterns

    assignments = cluster_assignments(6, 3)
    agreements = []
    for concentration in (0.0, 0.5, 1.0, 2.0, 4.0):
        patterns, centroids = clustered_patterns(
            6, 512, concentration=concentration, n_clusters=3, seed=0,
            return_centroids=True)
        agreements.append(float(np.mean(patterns == centroids[assignments])))
    assert agreements == sorted(agreements)
    assert agreements[0] == pytest.approx(0.5, abs=0.05)   # chance
    assert agreements[-1] > 0.99


def test_returning_centroids_does_not_change_the_patterns():
    """The flag must not perturb the draw."""
    from src.patterns.patterns import clustered_patterns

    kwargs = dict(n_patterns=5, n_neurons=32, concentration=1.0, n_clusters=2,
                  seed=3)
    plain = clustered_patterns(**kwargs)
    with_centroids, _ = clustered_patterns(**kwargs, return_centroids=True)
    np.testing.assert_array_equal(plain, with_centroids)
