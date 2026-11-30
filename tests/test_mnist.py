"""The mnist pattern source: resizable, binarised, class-balanced."""

import numpy as np
import pytest

from src.patterns import get_patterns
from src.patterns.mnist import (load_mnist, mnist_labels, mnist_patterns,
                               mnist_reference)


@pytest.fixture(scope="session", autouse=True)
def cached_mnist():
    """Download once per session, or skip the whole module if unreachable."""
    try:
        mnist_patterns(2, n_neurons=49)
    except Exception as exc:                       # noqa: BLE001
        pytest.skip(f"MNIST unavailable: {exc}")


@pytest.mark.parametrize("n_neurons,side", [(49, 7), (196, 14), (784, 28)])
def test_resizing_controls_the_neuron_count(n_neurons, side):
    """D is the config's knob; side = sqrt(D) is derived, never passed."""
    patterns = get_patterns("mnist", n_patterns=6, n_neurons=n_neurons)
    assert patterns.shape == (6, n_neurons)
    assert patterns.reshape(6, side, side).shape == (6, side, side)


def test_patterns_are_the_project_spin_convention():
    patterns = get_patterns("mnist", n_patterns=8, n_neurons=196)
    assert patterns.dtype == np.float64
    assert set(np.unique(patterns)) <= {-1.0, 1.0}


def test_a_non_square_neuron_count_is_rejected():
    """MNIST digits are square images; D must be side**2."""
    with pytest.raises(ValueError, match="perfect square"):
        get_patterns("mnist", n_patterns=4, n_neurons=200)


def test_deterministic_in_the_seed():
    a = get_patterns("mnist", n_patterns=6, n_neurons=196, seed=1)
    b = get_patterns("mnist", n_patterns=6, n_neurons=196, seed=1)
    c = get_patterns("mnist", n_patterns=6, n_neurons=196, seed=2)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_classes_are_balanced_round_robin():
    """One digit per class in turn, so K=20 gives exactly two of each.

    Balanced on purpose: the class IS the cluster, which is what lets the
    log C prediction be tested on real data.
    """
    labels = mnist_labels(20, seed=0)
    counts = np.bincount(labels, minlength=10)
    assert counts.tolist() == [2] * 10


def test_labels_line_up_with_patterns():
    labels = mnist_labels(10, n_neurons=196, seed=3)
    patterns = get_patterns("mnist", n_patterns=10, n_neurons=196, seed=3)
    assert len(labels) == len(patterns) == 10


def test_downsampling_keeps_ink_in_every_digit():
    """No digit may vanish into all-background at the smallest useful size.

    The bound is loose on purpose: at 7x7 a thin "1" is legitimately two lit
    pixels out of 49. That sparsity is a property of the data, not a
    preprocessing failure -- see test_digits_are_dominated_by_shared_background,
    which pins the consequence rather than hiding it.
    """
    patterns = get_patterns("mnist", n_patterns=10, n_neurons=49)
    ink = (patterns > 0).mean(axis=1)
    assert np.all(ink > 0.02), f"a digit went blank: {ink.min():.3f}"
    assert np.all(ink < 0.9)


def test_digits_are_dominated_by_shared_background():
    """Most of a digit is paper, so any two digits agree on most pixels.

    Recorded because it drives the Gram matrix: a baseline overlap near
    (1-2f)^2 * D for ink fraction f has nothing to do with which digits these
    are, and any entropy result has to be read against it.
    """
    patterns = get_patterns("mnist", n_patterns=16, n_neurons=196, seed=0)
    ink = (patterns > 0).mean()
    off = ~np.eye(16, dtype=bool)
    overlap = (patterns @ patterns.T / 196)[off].mean()
    assert ink < 0.3, "expected digits to be mostly background"
    assert overlap > 0.4, f"expected a large shared-background overlap, got {overlap:.3f}"


def test_real_digits_are_more_correlated_than_random_spins():
    """The point of using MNIST: a shared background and shared strokes give
    a Gram matrix far from the identity, unlike the iid source."""
    digits = get_patterns("mnist", n_patterns=16, n_neurons=196, seed=0)
    random = get_patterns("random", n_patterns=16, n_neurons=196, seed=0)
    off = ~np.eye(16, dtype=bool)
    mnist_overlap = np.abs(digits @ digits.T / 196)[off].mean()
    random_overlap = np.abs(random @ random.T / 196)[off].mean()
    assert mnist_overlap > 3 * random_overlap


# -- selecting a subset of the digit classes ---------------------------------


def test_only_the_requested_classes_appear():
    """The headline use: a two-class memory of 3s and 8s."""
    labels = mnist_labels(10, n_neurons=196, seed=0, classes=[3, 8])
    assert set(labels.tolist()) == {3, 8}


def test_a_subset_is_still_balanced_round_robin():
    """K cycles over the SELECTED classes, so K=9 over three gives three each."""
    labels = mnist_labels(9, n_neurons=196, seed=0, classes=[1, 2, 3])
    counts = {digit: int((labels == digit).sum()) for digit in (1, 2, 3)}
    assert counts == {1: 3, 2: 3, 3: 3}


def test_the_cycle_follows_the_order_given():
    labels = mnist_labels(4, n_neurons=196, seed=0, classes=[7, 0])
    assert labels.tolist() == [7, 0, 7, 0]


def test_string_labels_are_accepted():
    """Experiment configs and notebooks hand over strings; '3' is the digit 3."""
    from_ints = mnist_labels(6, n_neurons=196, seed=0, classes=[1, 2, 3])
    from_strings = mnist_labels(6, n_neurons=196, seed=0, classes=["1", "2", "3"])
    np.testing.assert_array_equal(from_ints, from_strings)


def test_a_single_class_is_allowed():
    labels = mnist_labels(5, n_neurons=196, seed=0, classes=[4])
    assert labels.tolist() == [4] * 5


def test_subsetting_does_not_reshuffle_the_draw():
    """The digits of a selected class are the ones the full draw gave it.

    Pinned because the alternative is a trap: if the generator were consumed
    only for the selected classes, narrowing the selection would silently
    change WHICH 3s you get, and a class-subset run could not be compared
    against the balanced run it was carved out of.
    """
    full = get_patterns("mnist", n_patterns=20, n_neurons=196, seed=0)
    full_labels = mnist_labels(20, n_neurons=196, seed=0)
    threes = get_patterns("mnist", n_patterns=2, n_neurons=196, seed=0,
                          classes=[3])
    np.testing.assert_array_equal(threes, full[full_labels == 3])


def test_classes_none_is_the_balanced_default():
    """The new argument must not perturb any existing run."""
    default = get_patterns("mnist", n_patterns=12, n_neurons=196, seed=5)
    explicit = get_patterns("mnist", n_patterns=12, n_neurons=196, seed=5,
                            classes=None)
    ten = get_patterns("mnist", n_patterns=12, n_neurons=196, seed=5,
                       classes=list(range(10)))
    np.testing.assert_array_equal(default, explicit)
    np.testing.assert_array_equal(default, ten)


def test_patterns_and_labels_agree_on_the_subset():
    labels = mnist_labels(6, n_neurons=49, seed=2, classes=[0, 9])
    patterns = get_patterns("mnist", n_patterns=6, n_neurons=49, seed=2,
                            classes=[0, 9])
    assert len(labels) == len(patterns) == 6
    assert set(labels.tolist()) == {0, 9}


@pytest.mark.parametrize("bad,match", [
    ([], "at least one"),
    ([1, 1, 2], "duplicate"),
    ([10], "0 to 9"),
    ([-1], "0 to 9"),
    (["three"], "digit class"),
    (3, "a list"),
])
def test_a_malformed_class_list_is_rejected(bad, match):
    with pytest.raises(ValueError, match=match):
        mnist_labels(4, n_neurons=49, seed=0, classes=bad)


def test_asking_for_more_digits_than_a_class_holds_names_the_class():
    """The cached split has ~1000 per class, so this is reachable only in the
    message -- but the message is the whole point of the check."""
    with pytest.raises(ValueError, match="class 5"):
        mnist_labels(5000, n_neurons=49, seed=0, classes=[5])


# --------------------------------------------------------------------------
# Splits: the 60k train split for generalisation experiments.
# --------------------------------------------------------------------------

def test_the_train_split_is_the_60k_set():
    images, labels = load_mnist(split="train")
    assert images.shape == (60000, 28, 28)
    assert labels.shape == (60000,)


def test_the_default_split_is_still_the_test_split():
    """Every existing config must keep drawing the same digits."""
    import hashlib
    images, _ = load_mnist()
    assert images.shape == (10000, 28, 28)
    # Fingerprint recorded before the split option existed.
    default = mnist_patterns(6, n_neurons=49, seed=2)
    assert hashlib.sha256(default.tobytes()).hexdigest() == (
        "3364c6b2f5e362ffcc39f86b676fa88c75d1e8c2d85c78831d5d93bf8387f4e5")
    np.testing.assert_array_equal(
        mnist_patterns(6, n_neurons=49, seed=2),
        mnist_patterns(6, n_neurons=49, seed=2, split="test"))


def test_the_split_changes_the_digits():
    train = mnist_patterns(6, n_neurons=196, seed=0, split="train")
    test = mnist_patterns(6, n_neurons=196, seed=0, split="test")
    assert not np.array_equal(train, test)


def test_an_unknown_split_is_rejected():
    with pytest.raises(ValueError, match="split"):
        load_mnist(split="validation")


def test_return_labels_matches_mnist_labels():
    patterns, labels = mnist_patterns(10, n_neurons=196, seed=3,
                                      return_labels=True, split="train")
    np.testing.assert_array_equal(
        labels, mnist_labels(10, n_neurons=196, seed=3, split="train"))
    assert len(patterns) == 10


def test_a_reference_set_is_balanced_labelled_and_deterministic():
    spins, labels = mnist_reference(20, n_neurons=196, split="test", seed=1)
    assert spins.shape == (20, 196)
    assert labels.dtype.kind == "i"
    np.testing.assert_array_equal(np.bincount(labels, minlength=10), [2] * 10)
    again, _ = mnist_reference(20, n_neurons=196, split="test", seed=1)
    np.testing.assert_array_equal(spins, again)


def test_get_patterns_passes_the_split_through():
    np.testing.assert_array_equal(
        get_patterns("mnist", n_patterns=4, n_neurons=49, seed=0,
                     split="train"),
        mnist_patterns(4, n_neurons=49, seed=0, split="train"))


def test_get_patterns_rejects_a_split_for_other_sources():
    with pytest.raises(ValueError, match="split"):
        get_patterns("random", n_patterns=4, n_neurons=16, split="train")


def test_loading_a_split_twice_returns_the_cached_arrays():
    first = load_mnist(split="test")
    second = load_mnist(split="test")
    assert first[0] is second[0] and first[1] is second[1]
    assert not first[0].flags.writeable


def test_mnist_reference_accepts_a_cache_dir():
    from src.patterns.mnist import CACHE_DIR
    spins, labels = mnist_reference(10, n_neurons=49, seed=0,
                                    cache_dir=CACHE_DIR)
    assert spins.shape == (10, 49) and len(labels) == 10


def test_threshold_none_keeps_the_greyscale_in_the_unit_interval():
    grey = mnist_patterns(20, n_neurons=196, threshold=None, seed=0)
    binary = mnist_patterns(20, n_neurons=196, seed=0)
    assert grey.min() >= -1.0 and grey.max() <= 1.0
    assert len(np.unique(grey)) > 2
    # the same digits: binarising the grey copy at 0 recovers the default
    np.testing.assert_array_equal(np.where(grey > 0.0, 1.0, -1.0), binary)
