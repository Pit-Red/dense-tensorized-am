import numpy as np

from src.generative.config import ExperimentConfig
from src.generative.data import draw_starts, load_group
from tests.generative.test_config import body


def cfg(**overrides):
    return ExperimentConfig.from_dict(body(**overrides))


def test_synthetic_group_shapes():
    data = load_group(cfg(), 6, seed=0)
    assert data.patterns.shape == (6, 16) and data.heldout.shape == (6, 16)
    assert data.readout.shape == (12, 16)
    assert len(data.labels) == 6 and len(data.readout_labels) == 12
    assert np.isfinite(data.knn_dist_patterns)


def test_starts_depend_on_the_seed_only():
    a = draw_starts(cfg(), seed=3)
    b = draw_starts(cfg(**{"descent.max_sweeps": 2}), seed=3)
    np.testing.assert_array_equal(a, b)
    assert a.shape == (5, 16)
    assert not np.array_equal(a, draw_starts(cfg(), seed=4))


def test_group_data_is_deterministic():
    a, b = load_group(cfg(), 6, seed=1), load_group(cfg(), 6, seed=1)
    np.testing.assert_array_equal(a.patterns, b.patterns)
    np.testing.assert_array_equal(a.readout, b.readout)


import pytest

from src.patterns.mnist import mnist_patterns


def mnist_cfg(**overrides):
    base = {"data.source": "mnist", "data.n_neurons": 49,
            "model.states": "circle"}
    base.update(overrides)
    return cfg(**base)


@pytest.fixture(scope="module")
def mnist_available():
    try:
        mnist_patterns(2, n_neurons=49)
    except Exception as exc:                       # noqa: BLE001
        pytest.skip(f"MNIST unavailable: {exc}")


def test_grey_group_keeps_the_greyscale_everywhere(mnist_available):
    data = load_group(mnist_cfg(**{"data.grey": True}), 6, seed=0)
    for array in (data.patterns, data.heldout, data.readout):
        assert array.min() >= -1.0 and array.max() <= 1.0
        assert len(np.unique(array)) > 2
    binary = load_group(mnist_cfg(), 6, seed=0)
    np.testing.assert_array_equal(np.where(data.patterns > 0, 1.0, -1.0),
                                  binary.patterns)
    assert np.isfinite(data.knn_dist_patterns)


def test_train_rest_heldout_continues_the_stored_draw(mnist_available):
    rest = mnist_cfg(**{"model.states": "binary",
                        "data.heldout": "train_rest"})
    data = load_group(rest, 6, seed=0)
    # The stored digits are exactly those of the default design ...
    default = load_group(mnist_cfg(**{"model.states": "binary"}), 6, seed=0)
    np.testing.assert_array_equal(data.patterns, default.patterns)
    np.testing.assert_array_equal(data.labels, default.labels)
    np.testing.assert_array_equal(data.readout, default.readout)
    # ... and the held-out ones are the next K of the same train draw, which
    # pops each class pool without replacement, so the two are disjoint.
    both, labels = mnist_patterns(12, n_neurons=49, split="train", seed=0,
                                  return_labels=True)
    np.testing.assert_array_equal(data.patterns, both[:6])
    np.testing.assert_array_equal(data.heldout, both[6:])
    # The round-robin carries on where the stored digits stopped.
    assert labels[6:].tolist() == [6, 7, 8, 9, 0, 1]


def test_train_rest_heldout_lifts_the_test_split_cap(mnist_available):
    # The test split holds 892 fives, so a balanced held-out set of K = 9000
    # cannot come from it; the remaining train digits have room.
    binary = {"model.states": "binary"}
    with pytest.raises(ValueError, match="class 5"):
        load_group(mnist_cfg(**binary), 9000, seed=0)
    data = load_group(mnist_cfg(**binary, **{"data.heldout": "train_rest"}),
                      9000, seed=0)
    assert data.patterns.shape == data.heldout.shape == (9000, 49)


def test_uniform_starts_are_grey_and_seeded():
    c = cfg(**{"model.states": "circle", "generation.starts": "uniform"})
    a, b = draw_starts(c, seed=2), draw_starts(c, seed=2)
    np.testing.assert_array_equal(a, b)
    assert a.shape == (5, 16)
    assert a.min() >= -1.0 and a.max() <= 1.0 and len(np.unique(a)) > 2


def test_binary_starts_are_unchanged_by_the_circle_switch():
    np.testing.assert_array_equal(
        draw_starts(cfg(**{"model.states": "circle"}), seed=3),
        draw_starts(cfg(), seed=3))


@pytest.fixture(scope="module")
def fashion_available():
    from src.patterns.fashion_mnist import fashion_patterns
    try:
        fashion_patterns(2, n_neurons=49)
    except Exception as exc:                       # noqa: BLE001
        pytest.skip(f"Fashion-MNIST unavailable: {exc}")


def test_fashion_group_in_both_versions(fashion_available):
    from src.patterns.fashion_mnist import THRESHOLD
    fashion = {"data.source": "fashion_mnist"}
    grey = load_group(mnist_cfg(**fashion, **{"data.grey": True}), 6, seed=0)
    binary = load_group(mnist_cfg(**fashion), 6, seed=0)
    for array in (grey.patterns, grey.heldout, grey.readout):
        assert array.min() >= -1.0 and array.max() <= 1.0
        assert len(np.unique(array)) > 2
    for array in (binary.patterns, binary.heldout, binary.readout):
        assert set(np.unique(array)) <= {-1.0, 1.0}
    cut = 2.0 * THRESHOLD - 1.0
    np.testing.assert_array_equal(np.where(grey.patterns > cut, 1.0, -1.0),
                                  binary.patterns)
    np.testing.assert_array_equal(grey.labels, binary.labels)
    assert np.isfinite(grey.knn_dist_patterns)


def test_synthetic_group_keeps_its_hidden_prototypes():
    from src.patterns.patterns import clustered_patterns
    c = cfg()
    data = load_group(c, 6, seed=1)
    d = c.data
    spins, centroids = clustered_patterns(
        2 * 6 + c.generation.readout_size, d.n_neurons, d.concentration,
        n_clusters=d.n_clusters, seed=1, return_centroids=True)
    np.testing.assert_array_equal(data.prototypes, centroids)
    np.testing.assert_array_equal(data.patterns, spins[:6])


def test_image_groups_have_no_prototypes(mnist_available):
    assert load_group(mnist_cfg(**{"model.states": "binary"}), 6,
                      seed=0).prototypes is None


def bas_cfg():
    from tests.generative.test_config import bas
    return ExperimentConfig.from_dict(bas())


def test_bars_stripes_group_stores_a_seeded_subset_of_the_dataset():
    from src.patterns.bars_stripes import bars_and_stripes
    every, labels = bars_and_stripes(4)
    data = load_group(bas_cfg(), 15, seed=0)
    assert data.patterns.shape == (15, 16)
    assert len(np.unique(data.patterns, axis=0)) == 15
    rows = {p.tobytes(): i for i, p in enumerate(every)}
    index = [rows[p.tobytes()] for p in data.patterns]
    np.testing.assert_array_equal(data.labels, labels[index])
    # No held-out set: validity is checked exactly instead.
    assert data.heldout is None
    # The read-out reference is the whole dataset.
    np.testing.assert_array_equal(data.readout, every)
    np.testing.assert_array_equal(data.readout_labels, labels)
    other = load_group(bas_cfg(), 15, seed=1)
    assert not np.array_equal(data.patterns, other.patterns)
    np.testing.assert_array_equal(
        load_group(bas_cfg(), 15, seed=0).patterns, data.patterns)


def test_second_subset_is_the_next_k_of_the_stored_draw(mnist_available):
    binary = {"model.states": "binary"}
    a = load_group(mnist_cfg(**binary), 10, seed=0)
    b = load_group(mnist_cfg(**binary, **{"data.subset": "second"}), 10,
                   seed=0)
    both = mnist_patterns(20, n_neurons=49, split="train", seed=0)
    np.testing.assert_array_equal(a.patterns, both[:10])
    np.testing.assert_array_equal(b.patterns, both[10:])
    # Balanced like A, and judged against the same held-out and readout sets.
    assert sorted(b.labels.tolist()) == sorted(a.labels.tolist())
    np.testing.assert_array_equal(a.heldout, b.heldout)
    np.testing.assert_array_equal(a.readout, b.readout)


def test_second_subset_is_images_only():
    with pytest.raises(ValueError, match="data.subset"):
        load_group(cfg(**{"data.subset": "second"}), 6, seed=0)
