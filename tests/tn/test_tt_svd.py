"""Path A: the dense interaction tensor and the TT-SVD sweep."""

import numpy as np
import pytest

from src.patterns import get_patterns
from src.tn.tt_svd import dense_interaction_tensor, tt_svd


def test_order_two_is_the_hopfield_matrix_with_its_diagonal():
    patterns = get_patterns("random", n_patterns=4, n_neurons=6, seed=0)
    dense = dense_interaction_tensor(patterns, 2)
    np.testing.assert_allclose(dense, patterns.T @ patterns)
    np.testing.assert_allclose(np.diag(dense), 4.0)      # T_ii = K


def test_order_three_matches_the_explicit_sum_over_patterns():
    patterns = get_patterns("random", n_patterns=3, n_neurons=4, seed=1)
    dense = dense_interaction_tensor(patterns, 3)
    expected = sum(np.einsum("i,j,k->ijk", p, p, p) for p in patterns)
    np.testing.assert_allclose(dense, expected)


def test_order_below_two_is_rejected():
    patterns = get_patterns("random", n_patterns=2, n_neurons=4, seed=0)
    with pytest.raises(ValueError, match="order"):
        dense_interaction_tensor(patterns, 1)


def test_dense_construction_refuses_to_exceed_the_cap():
    patterns = get_patterns("random", n_patterns=2, n_neurons=50, seed=0)
    with pytest.raises(ValueError, match="refusing"):
        dense_interaction_tensor(patterns, 6)          # 50**6 entries


@pytest.mark.parametrize("order", [2, 3, 4])
def test_tt_svd_round_trips_the_tensor(order):
    patterns = get_patterns("random", n_patterns=3, n_neurons=5, seed=2)
    dense = dense_interaction_tensor(patterns, order)
    tt, schmidt = tt_svd(dense)
    np.testing.assert_allclose(tt.to_dense(), dense, atol=1e-10)
    assert len(schmidt) == order - 1
    assert tt.n_sites == order
    assert tt.phys_dims == (5,) * order


def test_a_tolerance_is_what_sheds_the_numerically_zero_bonds():
    """The exact rank is K, but only eps actually drops the zero values."""
    patterns = get_patterns("random", n_patterns=3, n_neurons=6, seed=3)
    dense = dense_interaction_tensor(patterns, 4)
    exact, _ = tt_svd(dense)
    assert max(exact.bond_dims()) > 3          # no tolerance: zeros are kept
    trimmed, _ = tt_svd(dense, eps=1e-10)
    assert max(trimmed.bond_dims()) <= 3       # rank is bounded by K
    np.testing.assert_allclose(trimmed.to_dense(), dense, atol=1e-9)


def test_tt_svd_singular_values_are_descending_and_non_negative():
    patterns = get_patterns("random", n_patterns=3, n_neurons=5, seed=4)
    _, schmidt = tt_svd(dense_interaction_tensor(patterns, 3))
    for s in schmidt:
        assert np.all(s >= -1e-12)
        np.testing.assert_array_equal(s, np.sort(s)[::-1])


def test_tt_svd_truncation_caps_every_bond():
    patterns = get_patterns("random", n_patterns=5, n_neurons=6, seed=5)
    tt, _ = tt_svd(dense_interaction_tensor(patterns, 4), chi=2)
    assert max(tt.bond_dims()) <= 2


def test_tt_svd_needs_at_least_two_modes():
    with pytest.raises(ValueError, match="at least 2 modes"):
        tt_svd(np.arange(4.0))


def test_truncating_tt_svd_reports_the_retained_spectrum():
    """The spectrum must describe the train returned, as tt_round's does.

    Regression: recording each bond's values before discarding them makes
    len(schmidt[k]) exceed bond_dims()[k], so a caller computing entropy from
    the spectrum describes the object the truncation destroyed. The same defect
    was fixed in tt_round; path A must not keep it.
    """
    patterns = get_patterns("random", n_patterns=6, n_neurons=6, seed=8)
    tt, schmidt = tt_svd(dense_interaction_tensor(patterns, 4), chi=2)
    assert [len(s) for s in schmidt] == tt.bond_dims()
    for s in schmidt:
        assert len(s) <= 2
