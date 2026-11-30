"""Truncation diagnostics: discarded weight and energy error."""

import numpy as np
import pytest

from src.energy.dense_am import DenseAM
from src.energy.hopfield import Hopfield
from src.energy.separation import Polynomial
from src.metrics.truncation import (MAX_EXHAUSTIVE_NEURONS, all_states,
                                    energy_error, sample_states,
                                    truncation_error)
from src.patterns import get_patterns


def test_keeping_every_singular_value_discards_nothing():
    s = np.array([3.0, 2.0, 1.0])
    assert truncation_error(s, chi=3) == pytest.approx(0.0)
    assert truncation_error(s, chi=10) == pytest.approx(0.0)


def test_truncation_error_decreases_with_chi():
    s = np.array([5.0, 3.0, 2.0, 1.0, 0.5])
    errors = [truncation_error(s, chi) for chi in (1, 2, 3, 4, 5)]
    assert all(a >= b for a, b in zip(errors, errors[1:]))


def test_truncation_error_is_the_normalised_discarded_weight():
    """Keeping the largest of (4, 3) discards 3^2 of 5^2: sqrt(9/25) = 0.6."""
    s = np.array([3.0, 4.0])
    assert truncation_error(s, chi=1) == pytest.approx(0.6)


def test_all_states_enumerates_the_hypercube():
    states = all_states(3)
    assert states.shape == (8, 3)
    assert len({row.tobytes() for row in states}) == 8


def test_all_states_refuses_to_blow_up():
    with pytest.raises(ValueError, match=str(MAX_EXHAUSTIVE_NEURONS)):
        all_states(MAX_EXHAUSTIVE_NEURONS + 1)


def test_sample_states_shape_and_values():
    states = sample_states(25, 10, np.random.default_rng(0))
    assert states.shape == (10, 25)
    assert set(np.unique(states)) <= {-1.0, 1.0}


def test_energy_error_of_a_model_against_itself_is_zero():
    letters = get_patterns("letters")
    model = Hopfield(letters)
    states = sample_states(25, 8, np.random.default_rng(1))
    out = energy_error(model, model, states)
    assert out["mae"] == pytest.approx(0.0)
    assert out["max"] == pytest.approx(0.0)


def test_energy_error_detects_a_difference():
    letters = get_patterns("letters")
    states = sample_states(25, 8, np.random.default_rng(2))
    out = energy_error(Hopfield(letters),
                       DenseAM(letters, Polynomial(order=2)), states)
    assert out["mae"] > 0
    assert set(out) == {"mae", "max"}
