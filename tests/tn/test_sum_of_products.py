"""Building the energy MPS at bond chi without the exact bond-K train.

src.tn.sum_of_products writes Psi_hat = c * Phi, Phi = sum_mu (x)_i u_i^mu, a
sum of K unit product states, and compresses it two ways: batched addition
with rounding (the initialisation) and single-site variational sweeps (the
refinement). The exact construction of src.tn.neuron_mps is the oracle
throughout -- it is feasible at the sizes used here.
"""

import numpy as np
import pytest

from src.patterns import get_patterns
from src.tn.core import TensorTrain
from src.tn.neuron_mps import neuron_mps
from src.tn.sum_of_products import (batched_round, grow_left, grow_right,
                                    local_vectors, log_local_norm,
                                    log_overlap, product_sum_train,
                                    squared_norm, two_site_compress,
                                    variational_compress)
from src.tn.tt_round import tt_round


def random_patterns(n_patterns, n_neurons, seed):
    return get_patterns("random", n_patterns=n_patterns,
                        n_neurons=n_neurons, seed=seed)


def fidelity(a, b):
    """|<a|b>| / (||a|| ||b||), computed in the log domain."""
    _, ab = log_overlap(a, b)
    _, aa = log_overlap(a, a)
    _, bb = log_overlap(b, b)
    return float(np.exp(ab - 0.5 * (aa + bb)))


def exact_phi(patterns, beta):
    """The exact train for Phi = Psi_hat / c, from the existing builder."""
    train, _ = neuron_mps(patterns, beta)
    scale = np.exp(-log_local_norm(beta))
    return TensorTrain([a * scale for a in train.sites])


# --------------------------------------------------------------------------
# The product states.
# --------------------------------------------------------------------------

def test_local_vectors_are_unit_and_proportional_to_the_exact_cores():
    patterns = random_patterns(5, 7, seed=0)
    beta = 0.7
    u = local_vectors(patterns, beta)
    assert u.shape == (7, 5, 2)
    np.testing.assert_allclose(np.linalg.norm(u, axis=2), 1.0)
    train, _ = neuron_mps(patterns, beta)
    # Site 0 of the exact train is (1, 2, K): the raw local vectors.
    raw = train.sites[0][0].T
    np.testing.assert_allclose(raw / np.exp(log_local_norm(beta)), u[0])


def test_the_product_sum_train_is_phi_exactly():
    patterns = random_patterns(4, 6, seed=1)
    beta = 0.5
    built = product_sum_train(local_vectors(patterns, beta))
    np.testing.assert_allclose(built.to_dense(),
                               exact_phi(patterns, beta).to_dense(), atol=1e-12)


def test_squared_norm_matches_the_dense_tensor():
    patterns = random_patterns(6, 8, seed=2)
    beta = 0.4
    dense = exact_phi(patterns, beta).to_dense()
    u = local_vectors(patterns, beta)
    np.testing.assert_allclose(squared_norm(u), (dense ** 2).sum(), rtol=1e-10)
    # Chunking is an implementation detail; it must not change the answer.
    np.testing.assert_allclose(squared_norm(u, chunk=2), (dense ** 2).sum(),
                               rtol=1e-10)


def test_log_overlap_matches_the_dense_inner_product():
    a = exact_phi(random_patterns(3, 6, seed=3), 0.5)
    b = exact_phi(random_patterns(4, 6, seed=4), 0.5)
    sgn, log_abs = log_overlap(a, b)
    expected = float((a.to_dense() * b.to_dense()).sum())
    assert sgn == np.sign(expected)
    np.testing.assert_allclose(np.exp(log_abs), abs(expected), rtol=1e-10)


# --------------------------------------------------------------------------
# Initialisation: batched addition with rounding.
# --------------------------------------------------------------------------

def test_batched_round_is_exact_when_chi_reaches_the_rank():
    patterns = random_patterns(10, 8, seed=5)
    beta = 0.5
    u = local_vectors(patterns, beta)
    train = batched_round(u, chi=16, batch_size=3,
                          rng=np.random.default_rng(0))
    np.testing.assert_allclose(train.to_dense(),
                               exact_phi(patterns, beta).to_dense(),
                               atol=1e-10)


def test_batched_round_never_exceeds_chi():
    u = local_vectors(random_patterns(40, 12, seed=6), 0.5)
    train = batched_round(u, chi=5, batch_size=7,
                          rng=np.random.default_rng(0))
    assert max(train.bond_dims()) <= 5


def test_batched_round_rejects_a_bad_batch_size():
    u = local_vectors(random_patterns(4, 6, seed=7), 0.5)
    with pytest.raises(ValueError, match="batch_size"):
        batched_round(u, chi=2, batch_size=0, rng=np.random.default_rng(0))


# --------------------------------------------------------------------------
# Refinement: variational compression.
# --------------------------------------------------------------------------

def test_variational_is_exact_when_chi_reaches_the_rank():
    patterns = random_patterns(6, 8, seed=8)
    beta = 0.5
    u = local_vectors(patterns, beta)
    init = batched_round(u, chi=8, batch_size=2, rng=np.random.default_rng(0))
    train, history = variational_compress(init, u, n_sweeps=2)
    np.testing.assert_allclose(train.to_dense(),
                               exact_phi(patterns, beta).to_dense(),
                               atol=1e-10)
    assert history[-1] == pytest.approx(squared_norm(u), rel=1e-10)


def test_variational_overlap_never_decreases():
    u = local_vectors(random_patterns(30, 14, seed=9), 0.3)
    init = batched_round(u, chi=4, batch_size=4, rng=np.random.default_rng(1))
    _, history = variational_compress(init, u, n_sweeps=4, tol=0.0)
    assert np.all(np.diff(history) >= -1e-10 * history[-1])


@pytest.mark.parametrize("chi", [2, 4, 8])
def test_variational_is_at_least_as_faithful_as_svd_truncation(chi):
    """The existing path is one SVD sweep, quasi-optimal; this one optimises."""
    patterns = random_patterns(40, 16, seed=10)
    beta = 0.3
    exact = exact_phi(patterns, beta)
    reference, _ = tt_round(tt_round(exact)[0], chi=chi)
    u = local_vectors(patterns, beta)
    init = batched_round(u, chi=chi, batch_size=chi,
                         rng=np.random.default_rng(0))
    train, _ = variational_compress(init, u, n_sweeps=6)
    assert fidelity(train, exact) >= fidelity(reference, exact) - 1e-9


def test_the_error_is_the_norm_deficit_at_the_optimum():
    """||Phi - A||^2 = ||Phi||^2 - ||A||^2 once A is a stationary point."""
    patterns = random_patterns(25, 12, seed=11)
    beta = 0.4
    u = local_vectors(patterns, beta)
    init = batched_round(u, chi=4, batch_size=4, rng=np.random.default_rng(0))
    train, history = variational_compress(init, u, n_sweeps=20, tol=1e-14)
    dense_err = ((exact_phi(patterns, beta).to_dense()
                  - train.to_dense()) ** 2).sum()
    np.testing.assert_allclose(dense_err, squared_norm(u) - history[-1],
                               rtol=1e-6, atol=1e-10)


def test_variational_returns_a_right_canonical_train():
    u = local_vectors(random_patterns(20, 10, seed=12), 0.5)
    init = batched_round(u, chi=4, batch_size=4, rng=np.random.default_rng(0))
    train, _ = variational_compress(init, u, n_sweeps=2)
    for site in train.sites[1:]:
        left = site.shape[0]
        gram = np.einsum("aib,cib->ac", site, site)
        np.testing.assert_allclose(gram, np.eye(left), atol=1e-10)


def test_batch_order_does_not_matter_after_refinement():
    patterns = get_patterns("clustered", n_patterns=60, n_neurons=16, seed=13,
                            concentration=2.0, n_clusters=3)
    u = local_vectors(patterns, 0.5)
    trains = []
    for seed in (0, 1):
        init = batched_round(u, chi=6, batch_size=6,
                             rng=np.random.default_rng(seed))
        trains.append(variational_compress(init, u, n_sweeps=10)[0])
    assert fidelity(*trains) > 1 - 1e-6


# --------------------------------------------------------------------------
# The environment updates, against the explicit index sum.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("n_terms, chi_l, chi_r", [(7, 3, 5), (7, 5, 3),
                                                   (1, 1, 4), (6, 4, 1)])
def test_grow_left_is_the_three_index_sum(n_terms, chi_l, chi_r):
    """new[m, b] = sum_{a, s} left[m, a] site[a, s, b] u[m, s]."""
    rng = np.random.default_rng(30)
    left = rng.standard_normal((n_terms, chi_l))
    site = rng.standard_normal((chi_l, 2, chi_r))
    u = rng.standard_normal((n_terms, 2))
    want = np.zeros((n_terms, chi_r))
    for m in range(n_terms):
        for a in range(chi_l):
            for s in range(2):
                want[m] += left[m, a] * site[a, s] * u[m, s]
    np.testing.assert_allclose(grow_left(left, site, u), want,
                               rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("n_terms, chi_l, chi_r", [(7, 3, 5), (7, 5, 3),
                                                   (1, 4, 1), (6, 1, 4)])
def test_grow_right_is_the_three_index_sum(n_terms, chi_l, chi_r):
    """new[m, a] = sum_{s, b} site[a, s, b] u[m, s] right[m, b]."""
    rng = np.random.default_rng(31)
    right = rng.standard_normal((n_terms, chi_r))
    site = rng.standard_normal((chi_l, 2, chi_r))
    u = rng.standard_normal((n_terms, 2))
    want = np.zeros((n_terms, chi_l))
    for m in range(n_terms):
        for s in range(2):
            for b in range(chi_r):
                want[m] += site[:, s, b] * u[m, s] * right[m, b]
    np.testing.assert_allclose(grow_right(right, site, u), want,
                               rtol=1e-13, atol=1e-13)


# --------------------------------------------------------------------------
# Adaptive refinement: two-site sweeps, each bond truncated to a cutoff.
# --------------------------------------------------------------------------

def test_two_site_grows_a_chi_1_start_to_the_exact_train():
    """The point of two sites: bonds can widen, which single-site cannot do."""
    patterns = random_patterns(6, 8, seed=16)
    beta = 0.5
    u = local_vectors(patterns, beta)
    init = batched_round(u, chi=1, batch_size=6, rng=np.random.default_rng(0))
    single, _ = variational_compress(init, u, n_sweeps=4)
    assert max(single.bond_dims()) == 1
    train, kept, _ = two_site_compress(init, u, cutoff=0.0, n_sweeps=6)
    np.testing.assert_allclose(train.to_dense(),
                               exact_phi(patterns, beta).to_dense(),
                               atol=1e-10)
    assert kept[-1] == pytest.approx(squared_norm(u), rel=1e-10)


def test_two_site_never_exceeds_chi_max():
    u = local_vectors(random_patterns(40, 12, seed=17), 0.5)
    init = batched_round(u, chi=2, batch_size=8, rng=np.random.default_rng(0))
    train, _, _ = two_site_compress(init, u, cutoff=0.0, chi_max=5,
                                    n_sweeps=3)
    assert max(train.bond_dims()) <= 5


def test_two_site_discards_at_most_the_cutoff_at_every_bond():
    u = local_vectors(random_patterns(30, 14, seed=18), 0.4)
    init = batched_round(u, chi=2, batch_size=8, rng=np.random.default_rng(0))
    _, _, discarded = two_site_compress(init, u, cutoff=1e-3, n_sweeps=4)
    assert len(discarded) == 13
    assert np.all(np.asarray(discarded) <= 1e-3)


def test_two_site_widths_follow_the_entanglement():
    """Neurons every pattern agrees on factor out: their bonds stay at 1."""
    patterns = random_patterns(20, 12, seed=19)
    patterns[:, :6] = 1.0
    u = local_vectors(patterns, 0.5)
    init = batched_round(u, chi=2, batch_size=8, rng=np.random.default_rng(0))
    train, _, _ = two_site_compress(init, u, cutoff=1e-10, n_sweeps=6)
    assert train.bond_dims()[:6] == [1] * 6
    assert max(train.bond_dims()) > 4


def test_a_larger_cutoff_gives_a_smaller_train():
    u = local_vectors(random_patterns(40, 14, seed=20), 0.3)
    init = batched_round(u, chi=2, batch_size=8, rng=np.random.default_rng(0))
    sizes = [two_site_compress(init, u, cutoff=c, n_sweeps=4)[0]
             .num_parameters() for c in (1e-8, 1e-4, 1e-2)]
    assert sizes[0] > sizes[1] > sizes[2]


def test_two_site_error_is_the_norm_deficit():
    """<A|Phi> = ||A||^2 still holds: the centre is a truncated projection."""
    patterns = random_patterns(25, 12, seed=21)
    beta = 0.4
    u = local_vectors(patterns, beta)
    init = batched_round(u, chi=2, batch_size=4, rng=np.random.default_rng(0))
    train, kept, _ = two_site_compress(init, u, cutoff=1e-3, n_sweeps=4)
    dense_err = ((exact_phi(patterns, beta).to_dense()
                  - train.to_dense()) ** 2).sum()
    np.testing.assert_allclose(dense_err, squared_norm(u) - kept[-1],
                               rtol=1e-6, atol=1e-10)


@pytest.mark.parametrize("chi", [2, 4])
def test_two_site_at_a_fixed_cap_is_as_faithful_as_svd_truncation(chi):
    patterns = random_patterns(40, 16, seed=10)
    beta = 0.3
    exact = exact_phi(patterns, beta)
    reference, _ = tt_round(tt_round(exact)[0], chi=chi)
    u = local_vectors(patterns, beta)
    init = batched_round(u, chi=1, batch_size=8, rng=np.random.default_rng(0))
    train, _, _ = two_site_compress(init, u, cutoff=0.0, chi_max=chi,
                                    n_sweeps=8)
    assert fidelity(train, exact) >= fidelity(reference, exact) - 1e-9


def test_two_site_returns_a_right_canonical_train():
    u = local_vectors(random_patterns(20, 10, seed=22), 0.5)
    init = batched_round(u, chi=2, batch_size=4, rng=np.random.default_rng(0))
    train, _, _ = two_site_compress(init, u, cutoff=1e-4, n_sweeps=2)
    for site in train.sites[1:]:
        gram = np.einsum("aib,cib->ac", site, site)
        np.testing.assert_allclose(gram, np.eye(site.shape[0]), atol=1e-10)


@pytest.mark.parametrize("kwargs, match", [({"cutoff": -1e-3}, "cutoff"),
                                           ({"chi_max": 0}, "chi_max")])
def test_two_site_rejects_bad_arguments(kwargs, match):
    u = local_vectors(random_patterns(4, 6, seed=23), 0.5)
    init = batched_round(u, chi=1, batch_size=4, rng=np.random.default_rng(0))
    with pytest.raises(ValueError, match=match):
        two_site_compress(init, u, **{"cutoff": 0.0, **kwargs})


# --------------------------------------------------------------------------
# Stability at sizes the exact path cannot reach.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("beta", [0.25, 2.0])
def test_large_k_stays_finite(beta):
    patterns = random_patterns(2000, 196, seed=14)
    u = local_vectors(patterns, beta)
    init = batched_round(u, chi=8, batch_size=64,
                         rng=np.random.default_rng(0))
    train, history = variational_compress(init, u, n_sweeps=1)
    assert all(np.all(np.isfinite(a)) for a in train.sites)
    assert np.all(np.isfinite(history))
    # The kept weight is a positive fraction of Phi's, never more than all.
    assert 0 < history[-1] <= squared_norm(u) * (1 + 1e-10)


# --------------------------------------------------------------------------
# Progress bars: opt-in, and they must not change the result.
# --------------------------------------------------------------------------

def test_progress_bars_report_on_stderr_and_change_nothing(capsys):
    u = local_vectors(random_patterns(30, 12, seed=15), 0.5)
    quiet_init = batched_round(u, chi=4, batch_size=8,
                               rng=np.random.default_rng(0))
    quiet, quiet_kept = variational_compress(quiet_init, u, n_sweeps=3)
    assert capsys.readouterr().err == ""

    init = batched_round(u, chi=4, batch_size=8,
                         rng=np.random.default_rng(0), progress=True)
    train, kept = variational_compress(init, u, n_sweeps=3, progress=True)
    err = capsys.readouterr().err
    assert "rounding" in err and "sweeps" in err

    np.testing.assert_array_equal(kept, quiet_kept)
    for a, b in zip(train.sites, quiet.sites):
        np.testing.assert_array_equal(a, b)
