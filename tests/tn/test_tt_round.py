"""Path B2: two-sweep rounding, canonical forms, reduced density matrices."""

import numpy as np
import pytest

from src.patterns import get_patterns
from src.tn.core import TensorTrain
from src.tn.delta_mps import interaction_train
from src.tn.tt_round import site_reduced_density, to_mixed_canonical, tt_round
from src.tn.tt_svd import dense_interaction_tensor, tt_svd


def right_orthonormality_error(site):
    """||sum_{i,b} A[a,i,b] A[a',i,b] - I||, zero when right-orthonormal."""
    left = site.shape[0]
    gram = np.einsum("aib,cib->ac", site, site)
    return float(np.abs(gram - np.eye(left)).max())


@pytest.mark.parametrize("order", [2, 3, 4])
def test_rounding_preserves_the_tensor(order):
    patterns = get_patterns("random", n_patterns=3, n_neurons=5, seed=0)
    dense = dense_interaction_tensor(patterns, order)
    rounded, _ = tt_round(interaction_train(patterns, order))
    np.testing.assert_allclose(rounded.to_dense(), dense, atol=1e-10)


def test_rounding_leaves_every_site_but_the_first_right_orthonormal():
    patterns = get_patterns("random", n_patterns=3, n_neurons=5, seed=1)
    rounded, _ = tt_round(interaction_train(patterns, 4))
    for site in rounded.sites[1:]:
        assert right_orthonormality_error(site) < 1e-10


def test_rounding_reports_one_spectrum_per_bond():
    patterns = get_patterns("random", n_patterns=3, n_neurons=5, seed=2)
    rounded, schmidt = tt_round(interaction_train(patterns, 4))
    assert len(schmidt) == 3 == len(rounded.bond_dims())
    for s in schmidt:
        assert np.all(s >= -1e-12)
        np.testing.assert_array_equal(s, np.sort(s)[::-1])


@pytest.mark.parametrize("order", [3, 4])
def test_path_a_and_path_b_agree_on_every_spectrum(order):
    """Both untruncated routes give the true Schmidt values."""
    patterns = get_patterns("random", n_patterns=3, n_neurons=6, seed=3)
    _, from_a = tt_svd(dense_interaction_tensor(patterns, order))
    _, from_b = tt_round(interaction_train(patterns, order))
    assert len(from_a) == len(from_b)
    for a, b in zip(from_a, from_b):
        width = max(a.size, b.size)
        pad_a = np.zeros(width); pad_a[:a.size] = a
        pad_b = np.zeros(width); pad_b[:b.size] = b
        np.testing.assert_allclose(pad_a, pad_b, atol=1e-9)


def test_truncation_caps_every_bond_and_keeps_the_tensor_close():
    patterns = get_patterns("random", n_patterns=5, n_neurons=6, seed=4)
    dense = dense_interaction_tensor(patterns, 3)
    truncated, _ = tt_round(interaction_train(patterns, 3), chi=2)
    assert max(truncated.bond_dims()) <= 2
    # Truncation is lossy but not catastrophic: well under the tensor's norm.
    error = np.linalg.norm(truncated.to_dense() - dense)
    assert 0 < error < np.linalg.norm(dense)


def test_rounding_does_not_mutate_its_input():
    patterns = get_patterns("random", n_patterns=3, n_neurons=4, seed=5)
    tt = interaction_train(patterns, 3)
    before = [site.copy() for site in tt.sites]
    tt_round(tt, chi=1)
    for site, original in zip(tt.sites, before):
        np.testing.assert_array_equal(site, original)


def test_mixed_canonical_preserves_the_tensor_and_orthonormalises_both_sides():
    patterns = get_patterns("random", n_patterns=3, n_neurons=5, seed=6)
    tt = interaction_train(patterns, 4)
    dense = tt.to_dense()
    for centre in range(4):
        canon = to_mixed_canonical(tt, centre)
        np.testing.assert_allclose(canon.to_dense(), dense, atol=1e-10)
        for site in canon.sites[centre + 1:]:
            assert right_orthonormality_error(site) < 1e-10
        for site in canon.sites[:centre]:
            left, d, right = site.shape
            gram = site.reshape(left * d, right).T @ site.reshape(left * d, right)
            assert np.abs(gram - np.eye(right)).max() < 1e-10


def test_site_reduced_density_has_unit_trace_and_is_positive():
    patterns = get_patterns("random", n_patterns=3, n_neurons=5, seed=7)
    tt = interaction_train(patterns, 3)
    for site in range(3):
        rho = site_reduced_density(tt, site)
        assert rho.shape == (5, 5)
        np.testing.assert_allclose(np.trace(rho), 1.0, atol=1e-12)
        np.testing.assert_allclose(rho, rho.T, atol=1e-12)
        assert np.linalg.eigvalsh(rho).min() > -1e-10


def test_single_site_trains_are_rejected_by_rounding():
    single = TensorTrain([np.ones((1, 3, 1))])
    with pytest.raises(ValueError, match="at least 2 sites"):
        tt_round(single)


def random_train(n_sites=5, phys=3, bond=6, seed=0):
    """A random MPS with non-trivial bonds, for compression tests."""
    rng = np.random.default_rng(seed)
    dims = [1] + [bond] * (n_sites - 1) + [1]
    return TensorTrain([rng.normal(size=(dims[k], phys, dims[k + 1]))
                        for k in range(n_sites)])


def frobenius_error_squared(a, b):
    """||a - b||^2 from overlaps: <a,a> + <b,b> - 2<a,b>."""
    x, y = a.to_dense().ravel(), b.to_dense().ravel()
    return float(x @ x + y @ y - 2 * x @ y)


def test_adaptive_discarded_weights_bound_the_actual_error():
    """The standard MPS bound: ||psi - psi_trunc||^2 <= sum of discarded."""
    from src.tn.tt_round import compress_adaptive

    for delta in (0.5, 0.2, 0.05):
        train = random_train(seed=1)
        truncated, discarded, _ = compress_adaptive(
            train, delta=delta, chi_max=64, normalize=False)
        actual = frobenius_error_squared(train, truncated)
        assert actual <= sum(discarded) + 1e-9, (
            f"delta={delta}: actual {actual:.6g} exceeds bound "
            f"{sum(discarded):.6g}")


def test_adaptive_respects_the_requested_total_error():
    """sum of discarded <= delta^2 * norm^2 when chi_max does not bind."""
    from src.tn.tt_round import compress_adaptive

    train = random_train(seed=2)
    norm_sq = float((train.to_dense() ** 2).sum())
    for delta in (0.3, 0.1):
        _, discarded, _ = compress_adaptive(train, delta=delta, chi_max=64,
                                            normalize=False)
        assert sum(discarded) <= delta ** 2 * norm_sq + 1e-9


def test_decreasing_delta_increases_the_bond_dimensions():
    from src.tn.tt_round import compress_adaptive

    train = random_train(seed=3)
    previous = None
    for delta in (0.5, 0.2, 0.05, 0.001):
        _, _, chis = compress_adaptive(train, delta=delta, chi_max=64,
                                       normalize=False)
        if previous is not None:
            assert all(now >= before for now, before in zip(chis, previous)), (
                f"delta={delta}: bonds {chis} below {previous}")
        previous = chis


def test_adaptive_returns_one_entry_per_bond():
    from src.tn.tt_round import compress_adaptive

    train = random_train(n_sites=6, seed=4)
    truncated, discarded, chis = compress_adaptive(train, delta=0.1)
    assert len(discarded) == len(chis) == truncated.n_sites - 1 == 5
    assert chis == truncated.bond_dims()


def test_chi_max_binds_and_warns_naming_the_bond():
    from src.tn.tt_round import compress_adaptive

    train = random_train(seed=5)
    with pytest.warns(UserWarning, match="bond"):
        _, discarded, chis = compress_adaptive(train, delta=1e-12, chi_max=1)
    assert chis == [1, 1, 1, 1]
    assert sum(discarded) > 0


def test_a_generous_delta_is_lossless_at_full_rank():
    """delta=0 asks for no error, so nothing may be discarded."""
    from src.tn.tt_round import compress_adaptive

    train = random_train(seed=6)
    truncated, discarded, _ = compress_adaptive(train, delta=0.0, chi_max=64,
                                                normalize=False)
    assert max(discarded) < 1e-18
    np.testing.assert_allclose(truncated.to_dense(), train.to_dense(),
                               atol=1e-10)


def test_normalize_restores_the_input_norm():
    from src.tn.tt_round import compress_adaptive

    train = random_train(seed=7)
    norm = float(np.linalg.norm(train.to_dense()))
    lossy, _, _ = compress_adaptive(train, delta=0.4, chi_max=2,
                                    normalize=False)
    scaled, _, _ = compress_adaptive(train, delta=0.4, chi_max=2,
                                     normalize=True)
    assert np.linalg.norm(lossy.to_dense()) < norm
    assert np.linalg.norm(scaled.to_dense()) == pytest.approx(norm, rel=1e-9)


def test_adaptive_rejects_a_negative_delta():
    from src.tn.tt_round import compress_adaptive

    with pytest.raises(ValueError, match="delta"):
        compress_adaptive(random_train(), delta=-0.1)
