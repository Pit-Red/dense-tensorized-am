"""The fashion_mnist pattern source: MNIST's loader on Zalando's garments."""

import numpy as np
import pytest

from src.patterns import get_patterns
from src.patterns.fashion_mnist import (CLASS_NAMES, THRESHOLD, load_fashion,
                                        fashion_labels, fashion_patterns,
                                        fashion_reference)
from src.patterns.mnist import load_mnist


@pytest.fixture(scope="session", autouse=True)
def cached_fashion():
    """Download once per session, or skip the whole module if unreachable."""
    try:
        fashion_patterns(2, n_neurons=49)
    except Exception as exc:                       # noqa: BLE001
        pytest.skip(f"Fashion-MNIST unavailable: {exc}")


def test_both_splits_have_the_mnist_layout():
    test_images, test_labels = load_fashion()
    train_images, train_labels = load_fashion(split="train")
    assert test_images.shape == (10000, 28, 28)
    assert train_images.shape == (60000, 28, 28)
    assert np.bincount(test_labels).tolist() == [1000] * 10
    assert len(train_labels) == 60000


def test_it_is_not_the_digits():
    """A separate cache: the garments never overwrite or alias MNIST."""
    garments, _ = load_fashion()
    digits, _ = load_mnist()
    assert not np.array_equal(garments, digits)


def test_ten_named_classes():
    assert len(CLASS_NAMES) == 10
    assert CLASS_NAMES[0] == "T-shirt/top" and CLASS_NAMES[9] == "Ankle boot"


@pytest.mark.parametrize("n_neurons", [49, 196, 784])
def test_binary_patterns_are_spins(n_neurons):
    patterns = fashion_patterns(8, n_neurons=n_neurons)
    assert patterns.shape == (8, n_neurons) and patterns.dtype == np.float64
    assert set(np.unique(patterns)) <= {-1.0, 1.0}


def test_grey_patterns_keep_the_greyscale():
    """threshold=None: the continuous version for src.energy.circle_am."""
    grey = fashion_patterns(10, n_neurons=196, threshold=None)
    assert grey.min() >= -1.0 and grey.max() <= 1.0
    assert len(np.unique(grey)) > 2


def test_binary_is_the_grey_cut_at_the_threshold():
    """The two versions are the same garments, one cut and one not."""
    grey = fashion_patterns(10, n_neurons=196, threshold=None, seed=4)
    binary = fashion_patterns(10, n_neurons=196, seed=4)
    cut = 2.0 * THRESHOLD - 1.0
    np.testing.assert_array_equal(np.where(grey > cut, 1.0, -1.0), binary)


def test_the_default_cut_keeps_every_garment():
    """At MNIST's 0.5 dark garments vanish; the default must not lose any.

    Measured on 2000 test images at 14x14: the 0.5 cut leaves some garments
    with no lit pixel at all and keeps 56% of the silhouette; 0.1 keeps 90%
    and at least 12% of every image.
    """
    patterns = fashion_patterns(200, n_neurons=196, seed=0)
    ink = (patterns > 0).mean(axis=1)
    assert ink.min() > 0.05, f"a garment went blank: {ink.min():.3f}"
    assert THRESHOLD < 0.5


def test_classes_are_balanced_round_robin():
    labels = fashion_labels(20, seed=0)
    assert np.bincount(labels, minlength=10).tolist() == [2] * 10


def test_labels_line_up_with_patterns():
    patterns, labels = fashion_patterns(12, seed=3, return_labels=True)
    np.testing.assert_array_equal(labels, fashion_labels(12, seed=3))
    assert len(patterns) == 12


def test_a_class_subset():
    labels = fashion_labels(6, classes=[7, 9], seed=0)
    assert labels.tolist() == [7, 9, 7, 9, 7, 9]


def test_deterministic_in_the_seed():
    a = fashion_patterns(6, seed=1)
    np.testing.assert_array_equal(a, fashion_patterns(6, seed=1))
    assert not np.array_equal(a, fashion_patterns(6, seed=2))


def test_reference_is_labelled_and_grey_on_request():
    spins, labels = fashion_reference(20, split="test", threshold=None)
    assert spins.shape == (20, 196) and len(np.unique(spins)) > 2
    assert np.bincount(labels).tolist() == [2] * 10


def test_get_patterns_names_the_source():
    np.testing.assert_array_equal(
        get_patterns("fashion_mnist", n_patterns=6, n_neurons=49, seed=2,
                     classes=[1, 2], split="train"),
        fashion_patterns(6, n_neurons=49, seed=2, classes=[1, 2],
                         split="train"))


def test_a_non_square_neuron_count_is_rejected():
    with pytest.raises(ValueError, match="perfect square"):
        fashion_patterns(4, n_neurons=200)
