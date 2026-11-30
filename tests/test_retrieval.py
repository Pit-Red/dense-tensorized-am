"""Retrieval metrics: overlap, Hamming distance, success rate."""

import numpy as np
import pytest

from src.dynamics.asynchronous import run_async
from src.energy.dense_am import DenseAM
from src.energy.hopfield import Hopfield
from src.energy.separation import Polynomial
from src.metrics.retrieval import evaluate_retrieval, hamming, overlap
from src.patterns import get_patterns


@pytest.fixture
def letters():
    return get_patterns("letters")


def test_overlap_of_identical_states_is_one(letters):
    assert overlap(letters[0], letters[0]) == pytest.approx(1.0)


def test_overlap_of_opposite_states_is_minus_one(letters):
    assert overlap(letters[0], -letters[0]) == pytest.approx(-1.0)


def test_hamming_counts_differing_spins(letters):
    other = letters[0].copy()
    other[:4] *= -1
    assert hamming(letters[0], other) == 4


def test_uncorrupted_cues_are_always_retrieved(letters):
    out = evaluate_retrieval(
        Hopfield(letters), letters, run_async,
        n_cues=6, n_flips=0, max_sweeps=20, rng=np.random.default_rng(0),
    )
    assert out["retrieval_rate"] == pytest.approx(1.0)
    assert out["mean_overlap"] == pytest.approx(1.0)


def test_lightly_corrupted_cues_are_mostly_retrieved(letters):
    out = evaluate_retrieval(
        DenseAM(letters, Polynomial(order=4)), letters, run_async,
        n_cues=30, n_flips=3, max_sweeps=20, rng=np.random.default_rng(1),
    )
    assert out["retrieval_rate"] > 0.8


def test_result_keys_are_stable(letters):
    out = evaluate_retrieval(
        Hopfield(letters), letters, run_async,
        n_cues=4, n_flips=2, max_sweeps=10, rng=np.random.default_rng(2),
    )
    assert set(out) == {"retrieval_rate", "mean_overlap", "mean_sweeps",
                        "mean_final_energy"}
    assert all(isinstance(v, float) for v in out.values())


def test_mean_pairwise_overlap_is_zero_for_iid_patterns():
    from src.metrics.retrieval import mean_pairwise_overlap
    from src.patterns import get_patterns

    patterns = get_patterns("random", n_patterns=32, n_neurons=512, seed=0)
    assert abs(mean_pairwise_overlap(patterns)) < 0.05


def test_mean_pairwise_overlap_is_large_for_real_digits():
    """The "generic digit" floor: what a memory scores by returning nothing
    in particular. Real images share a background, so it is far from zero."""
    from src.metrics.retrieval import mean_pairwise_overlap
    from src.patterns import get_patterns

    digits = get_patterns("mnist", n_patterns=16, n_neurons=196, seed=0)
    assert mean_pairwise_overlap(digits) > 0.4


def test_mean_pairwise_overlap_excludes_the_diagonal():
    """A pattern's overlap with itself is 1 and would bias the floor upward."""
    import numpy as np

    from src.metrics.retrieval import mean_pairwise_overlap

    identical = np.ones((4, 16))
    assert mean_pairwise_overlap(identical) == pytest.approx(1.0)
    single = np.ones((1, 16))
    assert mean_pairwise_overlap(single) == pytest.approx(0.0)
