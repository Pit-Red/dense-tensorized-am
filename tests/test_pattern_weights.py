"""Inverse-density pattern weights."""

import numpy as np
import pytest

from src.energy.pattern_weights import pattern_weights


def random_patterns(n_patterns, n_neurons, seed):
    rng = np.random.default_rng(seed)
    return rng.choice([-1.0, 1.0], size=(n_patterns, n_neurons))


def test_log_rho_is_the_kernel_sum_over_hamming_distances():
    patterns, beta = random_patterns(7, 20, seed=0), 0.3
    _, log_rho = pattern_weights(patterns, beta, alpha=1.0)
    dist = (patterns[:, None, :] != patterns[None, :, :]).sum(axis=2)
    np.testing.assert_allclose(log_rho, np.log(np.exp(-beta * dist).sum(axis=1)),
                               rtol=1e-12)
    assert np.all(log_rho >= 0.0)          # the self term alone gives rho >= 1


def test_weights_have_mean_one():
    w, _ = pattern_weights(random_patterns(9, 16, seed=1), 0.2, alpha=0.7)
    assert w.mean() == pytest.approx(1.0, rel=1e-12)


def test_alpha_zero_weighs_every_pattern_exactly_one():
    w, _ = pattern_weights(random_patterns(9, 16, seed=2), 0.2, alpha=0.0)
    np.testing.assert_array_equal(w, np.ones(9))


def test_duplicates_share_the_weight_of_an_isolated_pattern():
    """Two copies of one pattern and one far away: rho = 2 and 1, so before
    normalisation the copies weigh 1/2 each and the isolated pattern 1."""
    a = np.ones(64)
    patterns = np.stack([a, a, -a])          # -a is 64 flips from a
    w, log_rho = pattern_weights(patterns, beta=1.0, alpha=1.0)
    np.testing.assert_allclose(np.exp(log_rho), [2.0, 2.0, 1.0], rtol=1e-12)
    raw = w / w[2]                           # undo the mean normalisation
    np.testing.assert_allclose(raw, [0.5, 0.5, 1.0], rtol=1e-12)


def test_chunking_does_not_change_the_result():
    patterns = random_patterns(50, 12, seed=3)
    whole = pattern_weights(patterns, 0.4, alpha=0.5)
    chunked = pattern_weights(patterns, 0.4, alpha=0.5, chunk=7)
    for x, y in zip(whole, chunked):
        np.testing.assert_allclose(x, y, rtol=1e-12)


def test_weights_need_pm1_patterns():
    with pytest.raises(ValueError, match="1"):
        pattern_weights(np.array([[0.5, -1.0], [1.0, 1.0]]), 0.2, alpha=1.0)


def test_memory_log_terms_are_each_memorys_log_term_of_the_energy():
    """exp of the terms sums to -beta E, so their softmax is each memory's
    share of the weighted energy."""
    from src.energy.dense_am import DenseAM
    from src.energy.pattern_weights import memory_log_terms
    from src.energy.separation import Exponential
    patterns, beta = random_patterns(5, 12, seed=4), 0.3
    log_w = np.random.default_rng(4).normal(size=5)
    states = random_patterns(3, 12, seed=5)
    terms = memory_log_terms(patterns, beta, states, log_w)
    dense = DenseAM(patterns, Exponential(beta=beta), log_weights=log_w)
    assert terms.shape == (3, 5)
    for row, state in zip(terms, states):
        assert np.exp(row).sum() == pytest.approx(-beta * dense.energy(state),
                                                  rel=1e-12)
