import numpy as np
import pytest

from src.generative.features import embed, feature_path, load_net, train_net
from src.patterns.mnist import mnist_patterns


@pytest.fixture(scope="module")
def mnist_available():
    try:
        mnist_patterns(2, n_neurons=49)
    except Exception as exc:                       # noqa: BLE001
        pytest.skip(f"MNIST unavailable: {exc}")


@pytest.fixture(scope="module")
def tiny_net(mnist_available, tmp_path_factory):
    root = tmp_path_factory.mktemp("features")
    path = feature_path("mnist", side=14, threshold=0.5, root=str(root))
    info = train_net("mnist", side=14, threshold=0.5, path=path, epochs=6,
                     limit=3000, seed=0)
    return path, info


def test_training_saves_a_net_that_beats_chance(tiny_net):
    path, info = tiny_net
    assert info["test_accuracy"] > 0.5          # chance is 0.1
    assert load_net(path) is not None


def test_embedding_is_deterministic_and_64_wide(tiny_net):
    path, _ = tiny_net
    net = load_net(path)
    states = mnist_patterns(20, n_neurons=196, split="test", seed=3)
    a, b = embed(net, states), embed(net, states)
    assert a.shape == (20, 64)
    np.testing.assert_array_equal(a, b)


def test_a_missing_net_names_the_command_that_trains_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="src.generative.features"):
        load_net(str(tmp_path / "absent.pt"))


def test_feature_path_separates_resolutions_and_cuts():
    assert (feature_path("mnist", 28, 0.5) != feature_path("mnist", 14, 0.5)
            != feature_path("fashion_mnist", 14, 0.5))
