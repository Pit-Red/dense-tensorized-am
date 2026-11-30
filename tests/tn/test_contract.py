"""Contraction against a state, environments, and the leave-one-out field."""

import numpy as np
import pytest

from src.patterns import get_patterns
from src.tn.contract import (contract_state, environments, loo_field,
                             open_leg_sum, site_matrices)
from src.tn.core import TensorTrain
from src.tn.delta_mps import interaction_train
from src.tn.tt_round import tt_round


def reference_energy_sum(patterns, x, order):
    """sum_mu (xi^mu . x)^n, the quantity the contraction must reproduce."""
    return float(np.sum((patterns @ x) ** order))


def reference_loo_field(patterns, x, order):
    """n * sum_mu xi_j^mu (xi^mu . x with x_j removed)^(n-1), for every j."""
    overlaps = patterns @ x
    loo = overlaps[:, None] - patterns * x[None, :]          # (K, N)
    return order * np.einsum("kj,kj->j", patterns, loo ** (order - 1))


@pytest.mark.parametrize("order", [2, 3, 4])
def test_contraction_reproduces_the_pattern_overlap_sum(order):
    patterns = get_patterns("random", n_patterns=3, n_neurons=8, seed=0)
    tt = interaction_train(patterns, order)
    rng = np.random.default_rng(0)
    for _ in range(5):
        x = rng.choice([-1.0, 1.0], size=8)
        assert contract_state(tt, x) == pytest.approx(
            reference_energy_sum(patterns, x, order), rel=1e-9
        )


def test_contraction_survives_rounding():
    patterns = get_patterns("random", n_patterns=3, n_neurons=8, seed=1)
    rounded, _ = tt_round(interaction_train(patterns, 3))
    x = np.random.default_rng(1).choice([-1.0, 1.0], size=8)
    assert contract_state(rounded, x) == pytest.approx(
        reference_energy_sum(patterns, x, 3), rel=1e-9
    )


def test_site_matrices_have_the_bond_shapes():
    patterns = get_patterns("random", n_patterns=3, n_neurons=6, seed=2)
    tt = interaction_train(patterns, 4)
    x = np.ones(6)
    for site, matrix in zip(tt.sites, site_matrices(tt, x)):
        assert matrix.shape == (site.shape[0], site.shape[2])


def test_environments_have_the_shapes_the_open_leg_needs():
    patterns = get_patterns("random", n_patterns=3, n_neurons=6, seed=3)
    tt = interaction_train(patterns, 4)
    lefts, rights = environments(tt, np.ones(6))
    for site, left, right in zip(tt.sites, lefts, rights):
        assert left.shape == (1, site.shape[0])
        assert right.shape == (site.shape[2], 1)


@pytest.mark.parametrize("order", [2, 3, 4])
def test_open_leg_sum_is_the_full_gradient(order):
    """Contracting all but one leg, summed over which leg, is -dE/dx."""
    patterns = get_patterns("random", n_patterns=3, n_neurons=7, seed=4)
    tt = interaction_train(patterns, order)
    x = np.random.default_rng(4).choice([-1.0, 1.0], size=7)
    got = open_leg_sum(tt, *environments(tt, x))
    # d/dx_j of sum_mu (xi^mu . x)^n = n sum_mu xi_j^mu (xi^mu . x)^(n-1)
    expected = order * np.einsum("kj,k->j", patterns, (patterns @ x) ** (order - 1))
    np.testing.assert_allclose(got, expected, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("order", [2, 3, 4])
def test_loo_field_excludes_the_neurons_own_contribution(order):
    patterns = get_patterns("random", n_patterns=3, n_neurons=7, seed=5)
    tt = interaction_train(patterns, order)
    x = np.random.default_rng(5).choice([-1.0, 1.0], size=7)
    np.testing.assert_allclose(
        loo_field(tt, x), reference_loo_field(patterns, x, order),
        rtol=1e-9, atol=1e-9,
    )


def test_loo_field_differs_from_the_full_gradient():
    patterns = get_patterns("random", n_patterns=3, n_neurons=7, seed=6)
    tt = interaction_train(patterns, 2)
    x = np.random.default_rng(6).choice([-1.0, 1.0], size=7)
    gradient = open_leg_sum(tt, *environments(tt, x))
    # At order 2 the difference is exactly 2 * T_jj * x_j = 2 * K * x_j.
    np.testing.assert_allclose(gradient - loo_field(tt, x), 2 * 3 * x, atol=1e-9)


def test_loo_field_survives_rounding():
    patterns = get_patterns("random", n_patterns=3, n_neurons=7, seed=7)
    rounded, _ = tt_round(interaction_train(patterns, 3))
    x = np.random.default_rng(7).choice([-1.0, 1.0], size=7)
    np.testing.assert_allclose(
        loo_field(rounded, x), reference_loo_field(patterns, x, 3),
        rtol=1e-9, atol=1e-9,
    )


def test_a_state_of_the_wrong_length_is_rejected():
    tt = interaction_train(get_patterns("random", n_patterns=2, n_neurons=5, seed=0), 3)
    with pytest.raises(ValueError, match="shape"):
        contract_state(tt, np.ones(4))
    with pytest.raises(ValueError, match="shape"):
        loo_field(tt, np.ones(4))


def test_mixed_physical_dimensions_are_rejected_by_the_field():
    """loo_field needs one state vector shared by every site."""
    tt = TensorTrain([np.ones((1, 3, 1)), np.ones((1, 4, 1))])
    with pytest.raises(ValueError, match="same physical dimension"):
        loo_field(tt, np.ones(3))
