"""Generalisation metrics: is a sample from noise novel, and is it good?"""

import numpy as np
import pytest

from src.dynamics.asynchronous import run_async
from src.dynamics.base import DynamicsResult
from src.energy.dense_am import DenseAM
from src.energy.separation import Exponential, Polynomial
from src.metrics.generalisation import (class_readout, effective_patterns,
                                        generate, memorisation_ratio,
                                        memorised, memory_weights,
                                        mixture_states, nearest_distance,
                                        paired_agreement, random_states,
                                        sample_diversity)
from src.patterns import get_patterns


def random(n, d, seed):
    return get_patterns("random", n_patterns=n, n_neurons=d, seed=seed)


# --------------------------------------------------------------------------
# generate
# --------------------------------------------------------------------------

def test_generate_returns_one_state_per_sample_and_flags_convergence():
    patterns = random(4, 32, seed=0)
    model = DenseAM(patterns, Polynomial(order=4))
    states, converged = generate(model, run_async, 6, max_sweeps=30,
                                 rng=np.random.default_rng(0))
    assert states.shape == (6, 32)
    assert set(np.unique(states)) <= {-1.0, 1.0}
    assert converged.dtype == bool and converged.all()


def test_generate_keeps_unconverged_runs():
    patterns = random(3, 16, seed=1)
    model = DenseAM(patterns, Polynomial(order=2))

    def never_settles(model, sigma0, *, max_sweeps, rng):
        return DynamicsResult(state=sigma0.copy(), converged=False)

    states, converged = generate(model, never_settles, 5, max_sweeps=1,
                                 rng=np.random.default_rng(0))
    assert states.shape == (5, 16)
    assert not converged.any()


def test_generate_passes_dynamics_options_through():
    patterns = random(3, 16, seed=2)
    model = DenseAM(patterns, Polynomial(order=2))
    seen = []

    def records(model, sigma0, *, max_sweeps, rng, temperature):
        seen.append(temperature)
        return DynamicsResult(state=sigma0.copy(), converged=True)

    generate(model, records, 2, max_sweeps=1, rng=np.random.default_rng(0),
             temperature=0.5)
    assert seen == [0.5, 0.5]


# --------------------------------------------------------------------------
# Novelty
# --------------------------------------------------------------------------

def test_nearest_distance_is_normalised_hamming():
    reference = np.array([[1.0, 1.0, 1.0, 1.0], [-1.0, -1.0, -1.0, -1.0]])
    sample = np.array([[1.0, 1.0, 1.0, -1.0]])
    dist, index = nearest_distance(sample, reference)
    assert dist[0] == pytest.approx(0.25)
    assert index[0] == 0


def test_mirrors_fold_the_distance():
    reference = np.array([[1.0, 1.0, 1.0, 1.0]])
    sample = -reference
    assert nearest_distance(sample, reference)[0][0] == pytest.approx(1.0)
    assert nearest_distance(sample, reference,
                            mirrors=True)[0][0] == pytest.approx(0.0)


def test_chunking_does_not_change_the_answer():
    samples, reference = random(50, 20, seed=3), random(30, 20, seed=4)
    a = nearest_distance(samples, reference)
    b = nearest_distance(samples, reference, chunk=7)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])


def test_a_training_pattern_is_memorised_with_ratio_zero():
    train, heldout = random(20, 64, seed=5), random(20, 64, seed=6)
    np.testing.assert_array_equal(memorisation_ratio(train, train, heldout), 0)
    assert memorised(train, train).all()


def test_a_fresh_draw_from_the_same_distribution_scores_about_one():
    """The calibration: no memorisation means train and held-out look alike."""
    train, heldout = random(50, 64, seed=7), random(50, 64, seed=8)
    fresh = random(200, 64, seed=9)
    ratio = memorisation_ratio(fresh, train, heldout)
    assert 0.85 < np.mean(ratio) < 1.15
    assert not memorised(fresh, train).any()


def test_a_duplicate_of_both_sets_is_ratio_zero_not_nan():
    train, heldout = random(5, 16, seed=10), random(5, 16, seed=11)
    heldout[0] = train[0]
    assert memorisation_ratio(train[:1], train, heldout)[0] == 0.0


def test_a_held_out_digit_is_infinitely_far_from_memorised():
    train, heldout = random(5, 64, seed=12), random(5, 64, seed=13)
    assert np.isinf(memorisation_ratio(heldout[:1], train, heldout)[0])


def test_unequal_reference_sizes_are_rejected():
    with pytest.raises(ValueError, match="same size"):
        memorisation_ratio(random(2, 16, 0), random(10, 16, 1),
                           random(20, 16, 2))


def test_mismatched_dimensions_are_rejected():
    with pytest.raises(ValueError, match="neurons"):
        nearest_distance(random(2, 16, 0), random(2, 20, 1))


def test_memorised_respects_tau():
    train = random(3, 100, seed=14)
    near = train[:1].copy()
    near[0, :3] *= -1                      # 3 of 100 flipped: d = 0.03
    assert not memorised(near, train, tau=0.02)[0]
    assert memorised(near, train, tau=0.05)[0]


# --------------------------------------------------------------------------
# Memory weights: which memories a state draws on
# --------------------------------------------------------------------------

def test_memory_weights_sum_to_one_per_state():
    patterns = random(8, 40, seed=20)
    states = random(5, 40, seed=21)
    p = memory_weights(patterns, Exponential(beta=0.3), states)
    assert p.shape == (5, 8)
    np.testing.assert_allclose(p.sum(axis=1), 1.0)
    assert memory_weights(patterns, Exponential(beta=0.3),
                          states[0]).shape == (8,)


def test_memory_weights_stay_finite_at_huge_beta_d():
    patterns = random(6, 100, seed=22)
    p = memory_weights(patterns, Exponential(beta=10.0), patterns[2])
    assert np.all(np.isfinite(p))
    assert p[2] == pytest.approx(1.0)


def test_recalling_one_memory_is_one_effective_pattern():
    patterns = random(10, 200, seed=23)
    n_eff = effective_patterns(patterns, Exponential(beta=1.0), patterns[0])
    assert n_eff == pytest.approx(1.0, abs=1e-6)


def test_a_state_equidistant_from_all_memories_uses_all_of_them():
    """Pattern mu is sigma with block mu flipped: every overlap is equal."""
    sigma = np.ones(40)
    patterns = np.tile(sigma, (4, 1))
    for mu in range(4):
        patterns[mu, 10 * mu:10 * (mu + 1)] = -1.0
    for separation in (Exponential(beta=0.5), Polynomial(order=4)):
        assert effective_patterns(patterns, separation,
                                  sigma) == pytest.approx(4.0)


def test_an_even_polynomial_treats_a_mirror_as_the_memory():
    patterns = random(5, 30, seed=24)
    state = random(1, 30, seed=25)[0]
    np.testing.assert_allclose(
        memory_weights(patterns, Polynomial(order=4), state),
        memory_weights(patterns, Polynomial(order=4), -state))


def test_an_odd_unrectified_polynomial_is_rejected():
    with pytest.raises(ValueError, match="negative"):
        memory_weights(random(3, 10, 0), Polynomial(order=3),
                       random(1, 10, 1)[0])


def test_no_memory_carrying_energy_gives_uniform_weights():
    """Rectified, and the state is anti-aligned with every memory."""
    patterns = np.ones((3, 6))
    p = memory_weights(patterns, Polynomial(order=2, rectified=True),
                       -np.ones(6))
    np.testing.assert_allclose(p, 1.0 / 3.0)


# --------------------------------------------------------------------------
# Quality, diversity, baselines
# --------------------------------------------------------------------------

def test_class_readout_recovers_the_reference_labels():
    reference = random(30, 50, seed=30)
    labels = np.arange(30) % 3
    cls, confidence, knn_dist = class_readout(reference, reference, labels,
                                              k=1)
    np.testing.assert_array_equal(cls, labels)
    np.testing.assert_allclose(confidence, 1.0)
    np.testing.assert_allclose(knn_dist, 0.0)


def test_class_readout_votes_among_clustered_neighbours():
    """Each centroid is classified by the noisy members of its cluster."""
    from src.patterns.patterns import cluster_assignments, clustered_patterns
    patterns, centroids = clustered_patterns(60, 64, 2.0, n_clusters=3,
                                             seed=31, return_centroids=True)
    labels = cluster_assignments(60, 3)
    cls, confidence, _ = class_readout(centroids, patterns, labels, k=5)
    np.testing.assert_array_equal(cls, [0, 1, 2])
    assert np.all(confidence >= 0.8)


def test_k_larger_than_the_reference_is_rejected():
    with pytest.raises(ValueError, match="k="):
        class_readout(random(1, 10, 0), random(3, 10, 1), np.zeros(3, int),
                      k=5)


def test_diversity_of_identical_samples_is_one_and_zero():
    samples = np.tile(random(1, 20, seed=32), (5, 1))
    assert sample_diversity(samples) == {"n_distinct": 1,
                                         "mean_pairwise": 0.0}


def test_diversity_of_a_state_and_its_mirror():
    state = random(1, 20, seed=33)[0]
    out = sample_diversity(np.stack([state, -state]))
    assert out == {"n_distinct": 2, "mean_pairwise": 1.0}


def test_random_states_are_spins():
    states = random_states(7, 30, np.random.default_rng(0))
    assert states.shape == (7, 30)
    assert set(np.unique(states)) <= {-1.0, 1.0}


def test_mixtures_are_spins_and_differ_from_each_component():
    patterns = random(10, 100, seed=34)
    states = mixture_states(patterns, 20, np.random.default_rng(0))
    assert states.shape == (20, 100)
    assert set(np.unique(states)) <= {-1.0, 1.0}
    dist, _ = nearest_distance(states, patterns)
    assert np.all(dist > 0.1)


def test_an_even_mixture_order_is_rejected():
    with pytest.raises(ValueError, match="odd"):
        mixture_states(random(5, 10, 0), 3, np.random.default_rng(0),
                       order=2)


def test_class_readout_chunking_does_not_change_the_answer():
    reference = random(40, 30, seed=35)
    labels = np.arange(40) % 4
    samples = random(25, 30, seed=36)
    whole = class_readout(samples, reference, labels, k=5)
    chunked = class_readout(samples, reference, labels, k=5, chunk=7)
    for a, b in zip(whole, chunked):
        np.testing.assert_array_equal(a, b)


def test_class_readout_rejects_misaligned_labels():
    with pytest.raises(ValueError, match="labels"):
        class_readout(random(2, 10, 0), random(5, 10, 1), np.zeros(6, int),
                      k=1)


def test_non_spin_states_are_rejected():
    with pytest.raises(ValueError, match="spins"):
        nearest_distance(np.array([[0.0, 1.0, 1.0]]), np.ones((2, 3)))


def test_diversity_matches_the_brute_force_mean():
    samples = random(30, 20, seed=40)
    d = (20 - samples @ samples.T) / 40.0
    expected = d[np.triu_indices(30, k=1)].mean()
    assert sample_diversity(samples)["mean_pairwise"] == pytest.approx(expected)



def test_paired_agreement_counts_identical_rows_and_mean_distance():
    a = random(4, 10, seed=50)
    b = a.copy()
    b[1, :5] *= -1                       # distance 0.5
    b[3] = -b[3]                         # distance 1.0
    out = paired_agreement(a, b)
    assert out == {"same_frac": 0.5, "mean_distance": pytest.approx(0.375)}


def test_paired_agreement_needs_equal_shapes():
    with pytest.raises(ValueError, match="pair"):
        paired_agreement(random(3, 10, 0), random(4, 10, 1))


from src.metrics.generalisation import (class_readout, cosine_distances,
                                        effective_patterns, memorisation_ratio,
                                        memorised, memory_weights,
                                        nearest_distance, sample_diversity)
from src.energy.separation import Exponential


def _spins(rng, n, d):
    return rng.choice([-1.0, 1.0], size=(n, d))


def test_continuous_distance_equals_hamming_on_spins():
    rng = np.random.default_rng(0)
    a, b = _spins(rng, 5, 30), _spins(rng, 7, 30)
    d_bin, i_bin = nearest_distance(a, b)
    d_con, i_con = nearest_distance(a, b, continuous=True)
    np.testing.assert_allclose(d_con, d_bin, atol=1e-12)
    np.testing.assert_array_equal(i_con, i_bin)


def test_continuous_metrics_equal_binary_ones_on_spins():
    rng = np.random.default_rng(1)
    samples, train, held = (_spins(rng, 6, 20), _spins(rng, 8, 20),
                            _spins(rng, 8, 20))
    labels = rng.integers(0, 3, 8)
    np.testing.assert_allclose(
        memorisation_ratio(samples, train, held, continuous=True),
        memorisation_ratio(samples, train, held), atol=1e-12)
    np.testing.assert_array_equal(memorised(samples, train, continuous=True),
                                  memorised(samples, train))
    for got, want in zip(class_readout(samples, held, labels, k=3,
                                       continuous=True),
                         class_readout(samples, held, labels, k=3)):
        np.testing.assert_allclose(got, want, atol=1e-12)
    a = sample_diversity(samples, continuous=True)
    b = sample_diversity(samples)
    assert a["n_distinct"] == b["n_distinct"]
    assert a["mean_pairwise"] == pytest.approx(b["mean_pairwise"], abs=1e-12)


def test_continuous_mode_is_scale_free_and_accepts_grey():
    rng = np.random.default_rng(2)
    train = _spins(rng, 4, 25)
    d, index = nearest_distance(0.3 * train, train, continuous=True)
    np.testing.assert_allclose(d, 0.0, atol=1e-12)
    np.testing.assert_array_equal(index, np.arange(4))
    with pytest.raises(ValueError):
        nearest_distance(0.3 * train, train)          # binary mode refuses


def test_a_zero_state_is_half_way_from_everything():
    rng = np.random.default_rng(3)
    d = cosine_distances(np.zeros((1, 10)), _spins(rng, 3, 10))
    np.testing.assert_allclose(d, 0.5)
    assert not np.isnan(sample_diversity(np.zeros((3, 10)),
                                         continuous=True)["mean_pairwise"])


def test_continuous_rejects_values_outside_the_unit_interval():
    with pytest.raises(ValueError):
        nearest_distance(np.full((1, 4), 1.5), np.ones((1, 4)),
                         continuous=True)


def test_continuous_distinct_count_rounds_last_digits():
    x = np.full((2, 6), 0.4)
    x[1] += 1e-9
    assert sample_diversity(x, continuous=True)["n_distinct"] == 1


def test_log_weights_replace_the_separation():
    rng = np.random.default_rng(4)
    patterns, states = _spins(rng, 5, 12), _spins(rng, 3, 12)
    sep = Exponential(beta=0.4)
    log_w = 0.4 * states @ patterns.T
    np.testing.assert_allclose(
        memory_weights(patterns, sep, states, log_weights=log_w),
        memory_weights(patterns, sep, states), atol=1e-12)
    np.testing.assert_allclose(
        effective_patterns(patterns, sep, states, log_weights=log_w),
        effective_patterns(patterns, sep, states), atol=1e-12)


def test_grey_distinct_count_merges_copies_across_the_rounding_grid():
    a = np.full(50, 0.1234565)
    x = np.stack([a, a + 4e-7, a - 4e-7])
    assert sample_diversity(x, continuous=True)["n_distinct"] == 1


def test_cosine_distances_are_never_negative():
    rng = np.random.default_rng(7)
    x = rng.uniform(-1, 1, size=(200, 196))
    assert cosine_distances(x, x).min() >= 0.0


def test_a_sample_equal_to_a_heldout_digit_has_infinite_ratio():
    rng = np.random.default_rng(8)
    train, held = rng.uniform(-1, 1, (5, 196)), rng.uniform(-1, 1, (5, 196))
    ratios = memorisation_ratio(held, train, held, continuous=True)
    assert np.all(np.isinf(ratios))


def test_prototype_overlap_is_the_best_signed_overlap_per_sample():
    from src.metrics.generalisation import prototype_overlap
    prototypes = np.array([[1, 1, 1, 1], [1, -1, 1, -1]], dtype=float)
    samples = np.array([[1, 1, 1, 1],      # prototype 0 exactly
                        [-1, -1, -1, -1],  # its negation: overlap -1 / +0
                        [1, -1, 1, 1]],    # 3 of 4 bits of prototype 1
                       dtype=float)
    np.testing.assert_allclose(prototype_overlap(samples, prototypes),
                               [1.0, 0.0, 0.5])
