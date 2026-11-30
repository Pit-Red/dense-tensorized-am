"""Classical Hopfield: Hebbian couplings, quadratic energy, threshold updates."""

import numpy as np
import pytest

from src.energy.base import EnergyModel, sign
from src.energy.hopfield import Hopfield
from src.patterns import get_patterns


@pytest.fixture
def letters():
    return get_patterns("letters")


def test_sign_maps_zero_to_plus_one():
    np.testing.assert_array_equal(sign(np.array([-0.5, 0.0, 0.5])), [-1.0, 1.0, 1.0])


def test_hopfield_is_an_energy_model(letters):
    assert isinstance(Hopfield(letters), EnergyModel)


def test_weights_match_the_prototype(letters, hopfield_prototype):
    ours = Hopfield(letters).W
    theirs = hopfield_prototype.train(list(letters))
    np.testing.assert_allclose(ours, theirs)


def test_weights_are_symmetric_with_zero_diagonal(letters):
    W = Hopfield(letters).W
    np.testing.assert_allclose(W, W.T)
    np.testing.assert_allclose(np.diag(W), 0.0)


def test_energy_matches_the_prototype(letters, hopfield_prototype):
    model = Hopfield(letters)
    W = hopfield_prototype.train(list(letters))
    rng = np.random.default_rng(0)
    for _ in range(5):
        state = rng.choice([-1.0, 1.0], size=25)
        assert model.energy(state) == pytest.approx(
            hopfield_prototype.energy(W, state)
        )


def test_field_excludes_the_neurons_own_contribution(letters):
    """The zero diagonal makes the leave-one-out exclusion automatic."""
    model = Hopfield(letters)
    state = letters[0].copy()
    flipped = state.copy()
    flipped[7] *= -1
    assert model.field(state, 7) == pytest.approx(model.field(flipped, 7))


def test_field_without_index_returns_every_field(letters):
    model = Hopfield(letters)
    state = letters[2]
    all_fields = model.field(state)
    assert all_fields.shape == (25,)
    for i in (0, 12, 24):
        assert all_fields[i] == pytest.approx(model.field(state, i))


def test_stored_patterns_are_fixed_points(letters):
    model = Hopfield(letters)
    for pattern in letters:
        np.testing.assert_array_equal(sign(model.field(pattern)), pattern)


def test_num_parameters_counts_independent_couplings(letters):
    assert Hopfield(letters).num_parameters() == 25 * 24 // 2


def test_rejects_wrong_state_length(letters):
    with pytest.raises(ValueError, match="25"):
        Hopfield(letters).energy(np.ones(10))


def test_rejects_patterns_with_non_pm1_entries():
    bits = np.array([[0.0, 1.0, 1.0, 0.0]])
    with pytest.raises(ValueError, match=r"\+-1"):
        Hopfield(bits)
