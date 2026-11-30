"""DenseAM energy and leave-one-out update rule [Krotov & Hopfield 2016]."""

import numpy as np
import pytest

from src.energy.base import sign
from src.energy.dense_am import DenseAM
from src.energy.hopfield import Hopfield
from src.energy.separation import Exponential, Polynomial
from src.patterns import get_patterns


@pytest.fixture
def letters():
    return get_patterns("letters")


def test_energy_is_minus_sum_F_of_overlaps(letters):
    sep = Polynomial(order=2)
    model = DenseAM(letters, sep)
    state = letters[1]
    overlaps = letters @ state
    assert model.energy(state) == pytest.approx(-float(np.sum(overlaps ** 2)))


def test_field_uses_the_leave_one_out_overlap(letters):
    """field_i = sum_mu xi_i^mu f( sum_{j != i} xi_j^mu sigma_j )."""
    sep = Polynomial(order=3)
    model = DenseAM(letters, sep)
    rng = np.random.default_rng(0)
    state = rng.choice([-1.0, 1.0], size=25)
    i = 11
    o_loo = letters @ state - letters[:, i] * state[i]
    expected = float(letters[:, i] @ sep.f(o_loo))
    assert model.field(state, i) == pytest.approx(expected)


def test_field_without_index_matches_per_index_calls(letters):
    model = DenseAM(letters, Polynomial(order=3))
    rng = np.random.default_rng(1)
    state = rng.choice([-1.0, 1.0], size=25)
    all_fields = model.field(state)
    assert all_fields.shape == (25,)
    for i in (0, 5, 17, 24):
        assert all_fields[i] == pytest.approx(model.field(state, i))


def test_dense_am_order_two_equals_hopfield_in_energy(letters):
    """E_dense = 2K (E_hop - D/2) exactly, for F(a) = a^2."""
    dense = DenseAM(letters, Polynomial(order=2))
    hop = Hopfield(letters)
    k, d = letters.shape
    rng = np.random.default_rng(2)
    for _ in range(10):
        state = rng.choice([-1.0, 1.0], size=d)
        assert dense.energy(state) == pytest.approx(
            2 * k * (hop.energy(state) - d / 2)
        )


def test_dense_am_order_two_equals_hopfield_in_field(letters):
    """The fields differ only by the positive factor 2K, so dynamics agree --
    away from exact ties, where floating point decides the tie differently."""
    dense = DenseAM(letters, Polynomial(order=2))
    hop = Hopfield(letters)
    k = letters.shape[0]
    rng = np.random.default_rng(3)
    for _ in range(10):
        state = rng.choice([-1.0, 1.0], size=25)
        dense_field = dense.field(state)
        hop_field = 2 * k * hop.field(state)
        # Hopfield's W = Xi^T Xi / K carries the rounding of the division by
        # K, while the order-2 dense field is integer-exact. Components whose
        # true value is 0 therefore differ by ~1e-15, and rtol alone would be
        # comparing against a desired value of ~1e-16, so atol is required.
        np.testing.assert_allclose(dense_field, hop_field, atol=1e-12)
        # Signs agree wherever the field is not an exact tie. ON a tie the
        # dense field is exactly 0.0 -> sign +1, while Hopfield's residual may
        # be slightly negative -> sign -1. That is an artifact of the 1/K
        # normalisation, not a difference between the two models, but it does
        # mean the two implementations can pick different neighbours from the
        # same state.
        not_tied = np.abs(dense_field) > 1e-12
        np.testing.assert_array_equal(sign(dense_field)[not_tied],
                                      sign(hop_field)[not_tied])


def test_energy_matches_the_prototype(letters, denseam_prototype):
    sep = Exponential(beta=denseam_prototype.BETA)
    model = DenseAM(letters, sep)
    rng = np.random.default_rng(4)
    for _ in range(5):
        state = rng.choice([-1.0, 1.0], size=25)
        assert model.energy(state) == pytest.approx(
            denseam_prototype.energy(letters, state)
        )


def test_field_signs_match_the_prototype(letters, denseam_prototype):
    """The prototype's field is ours times a positive constant, so signs agree."""
    beta = denseam_prototype.BETA
    model = DenseAM(letters, Exponential(beta=beta))
    rng = np.random.default_rng(5)
    state = rng.choice([-1.0, 1.0], size=25)
    for i in range(25):
        o_loo = letters @ state - letters[:, i] * state[i]
        m = o_loo.max()
        prototype_field = float(letters[:, i] @ np.exp(beta * (o_loo - m)))
        assert sign(model.field(state, i)) == sign(prototype_field)


def test_stored_patterns_are_fixed_points(letters):
    model = DenseAM(letters, Polynomial(order=4))
    for pattern in letters:
        np.testing.assert_array_equal(sign(model.field(pattern)), pattern)


def test_num_parameters_counts_the_stored_patterns(letters):
    assert DenseAM(letters, Polynomial()).num_parameters() == 3 * 25


def test_rejects_patterns_with_non_pm1_entries():
    bits = np.array([[0.0, 1.0, 1.0, 0.0]])
    with pytest.raises(ValueError, match=r"\+-1"):
        DenseAM(bits, Polynomial())


# --------------------------------------------------------------------------
# Per-pattern weights: E = -sum_mu w_mu F(a_mu).
# --------------------------------------------------------------------------

def _weighted_case(seed=0):
    rng = np.random.default_rng(seed)
    patterns = rng.choice([-1.0, 1.0], size=(6, 16))
    log_w = rng.normal(size=6)
    return patterns, log_w, rng.choice([-1.0, 1.0], size=(5, 16))


def test_weighted_energy_and_field_are_the_weighted_sums():
    patterns, log_w, states = _weighted_case()
    sep = Exponential(beta=0.3)
    model = DenseAM(patterns, sep, log_weights=log_w)
    w = np.exp(log_w)
    for state in states:
        a = patterns @ state
        assert model.energy(state) == pytest.approx(-float(w @ sep.F(a)),
                                                    rel=1e-12)
        o_loo = a[:, None] - patterns * state[None, :]
        np.testing.assert_allclose(
            model.field(state),
            np.einsum("kj,k,kj->j", patterns, w, sep.f(o_loo)), rtol=1e-12)


def test_weighted_batch_sweep_lowers_the_weighted_energy():
    patterns, log_w, states = _weighted_case(seed=1)
    model = DenseAM(patterns, Exponential(beta=0.3), log_weights=log_w)
    new, _ = model.batch_sweep(states)
    for before, after in zip(states, new):
        assert model.energy(after) <= model.energy(before) + 1e-12
    # A fixed point of the sweep is a fixed point of the weighted field.
    for _ in range(20):
        new, changed = model.batch_sweep(new)
        if not changed.any():
            break
    for state in new:
        np.testing.assert_array_equal(sign(model.field(state)), state)


@pytest.mark.parametrize("sep", [Exponential(beta=0.3), Polynomial(order=3)])
def test_zero_log_weights_are_bit_identical_to_none(sep):
    patterns, _, states = _weighted_case(seed=2)
    plain = DenseAM(patterns, sep)
    zero = DenseAM(patterns, sep, log_weights=np.zeros(6))
    for state in states:
        assert zero.energy(state) == plain.energy(state)
        np.testing.assert_array_equal(zero.field(state), plain.field(state))
    np.testing.assert_array_equal(zero.batch_sweep(states)[0],
                                  plain.batch_sweep(states)[0])


def test_log_weights_need_one_entry_per_pattern():
    patterns, _, _ = _weighted_case()
    with pytest.raises(ValueError, match="log_weights"):
        DenseAM(patterns, Exponential(beta=0.3), log_weights=np.zeros(5))
