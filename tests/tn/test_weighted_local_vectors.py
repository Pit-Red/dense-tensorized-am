"""Unit local vectors for +-1 and grey patterns [src.tn.sum_of_products]."""

import itertools

import numpy as np

from src.tn.sum_of_products import (local_vectors, log_local_norm,
                                    weighted_local_vectors)


def test_spins_give_exactly_the_old_vectors():
    rng = np.random.default_rng(0)
    patterns = rng.choice([-1.0, 1.0], size=(5, 9))
    perm = rng.permutation(9)
    u, site_log_norm = weighted_local_vectors(patterns, 0.7, perm)
    np.testing.assert_array_equal(u, local_vectors(patterns, 0.7, perm))
    assert site_log_norm == log_local_norm(0.7)


def test_grey_vectors_reproduce_psi_over_exp_d_beta_at_every_corner():
    rng = np.random.default_rng(1)
    patterns = rng.uniform(-1, 1, size=(3, 5))
    beta = 0.8
    u, site_log_norm = weighted_local_vectors(patterns, beta)
    d = patterns.shape[1]
    for corner in itertools.product([0, 1], repeat=d):
        sigma = np.where(np.array(corner) == 0, 1.0, -1.0)
        from_u = sum(np.prod([u[i, mu, corner[i]] for i in range(d)])
                     for mu in range(3)) * np.exp(d * site_log_norm)
        exact = np.exp(beta * patterns @ sigma - d * beta).sum()
        np.testing.assert_allclose(from_u, exact, rtol=1e-12)


def test_grey_vectors_are_unit_except_the_weighted_first_site():
    rng = np.random.default_rng(2)
    u, _ = weighted_local_vectors(rng.uniform(-1, 1, size=(4, 6)), 0.5)
    np.testing.assert_allclose(np.linalg.norm(u[1:], axis=2), 1.0)
    first = np.linalg.norm(u[0], axis=1)
    np.testing.assert_allclose(first.max(), 1.0)
    assert np.all(first > 0)
