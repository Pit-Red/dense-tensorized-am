"""Path B1: the exact train built straight from the patterns."""

import numpy as np
import pytest

from src.patterns import get_patterns
from src.tn.delta_mps import interaction_train
from src.tn.tt_svd import dense_interaction_tensor


@pytest.mark.parametrize("order", [2, 3, 4])
def test_train_reconstructs_the_dense_interaction_tensor(order):
    patterns = get_patterns("random", n_patterns=3, n_neurons=5, seed=0)
    tt = interaction_train(patterns, order)
    np.testing.assert_allclose(
        tt.to_dense(), dense_interaction_tensor(patterns, order), atol=1e-10
    )


def test_order_two_is_the_hopfield_matrix():
    patterns = get_patterns("letters")
    tt = interaction_train(patterns, 2)
    np.testing.assert_allclose(tt.to_dense(), patterns.T @ patterns)


def test_bond_dimension_is_exactly_the_pattern_count():
    patterns = get_patterns("random", n_patterns=4, n_neurons=7, seed=1)
    tt = interaction_train(patterns, 5)
    assert tt.bond_dims() == [4, 4, 4, 4]
    assert tt.n_sites == 5
    assert tt.phys_dims == (7,) * 5


def test_middle_sites_are_diagonal_in_the_pattern_index():
    patterns = get_patterns("random", n_patterns=3, n_neurons=4, seed=2)
    middle = interaction_train(patterns, 3).sites[1]      # (K, N, K)
    for i in range(4):
        np.testing.assert_allclose(middle[:, i, :], np.diag(patterns[:, i]))


def test_num_parameters_matches_the_closed_form():
    # 2*N*K for the two ends, plus (n-2) middle sites of N*K*K each.
    patterns = get_patterns("random", n_patterns=4, n_neurons=7, seed=3)
    tt = interaction_train(patterns, 4)
    assert tt.num_parameters() == 2 * 7 * 4 + 2 * 7 * 4 * 4


def test_order_below_two_is_rejected():
    patterns = get_patterns("random", n_patterns=2, n_neurons=4, seed=0)
    with pytest.raises(ValueError, match="order"):
        interaction_train(patterns, 1)


def test_non_two_dimensional_patterns_are_rejected():
    with pytest.raises(ValueError, match="2-D"):
        interaction_train(np.ones(5), 2)


def test_large_sizes_build_without_forming_the_dense_tensor():
    # 50**4 = 6.25e6 entries would be allocatable, 50**8 would not; the point
    # is that this path never allocates either.
    tt = interaction_train(get_patterns("random", n_patterns=8, n_neurons=50, seed=4), 8)
    assert tt.bond_dims() == [8] * 7
