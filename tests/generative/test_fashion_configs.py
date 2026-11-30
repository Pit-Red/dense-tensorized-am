"""The Fashion-MNIST large sweep is the MNIST one with only the data source
(and the name) changed, so every figure pairs point for point."""

import pytest

from src.generative.config import ExperimentConfig

TWINS = {  # fashion config: its MNIST original
    "gen_paper_fashion_large": "gen_paper_mnist_large",
    "gen_paper_fashion_large_snake": "gen_paper_mnist_large_snake",
    "gen_paper_fashion_large_dense": "gen_paper_mnist_large_dense",
    "gen_paper_fashion_large_snake_dense": "gen_paper_mnist_large_snake_dense",
    "gen_paper_fashion_large_chi800": "gen_paper_mnist_large_chi800",
    "gen_paper_fashion_large_snake_chi800":
        "gen_paper_mnist_large_snake_chi800",
}


def _load(name):
    return ExperimentConfig.from_yaml(f"configs/{name}.yaml")


@pytest.mark.parametrize("fashion, mnist", sorted(TWINS.items()))
def test_fashion_differs_from_mnist_only_in_source_and_name(fashion, mnist):
    f, m = _load(fashion).to_dict(), _load(mnist).to_dict()
    assert f.pop("name") == fashion
    m.pop("name")
    assert f["data"].pop("source") == "fashion_mnist"
    m["data"].pop("source")
    assert f == m


@pytest.mark.parametrize("main", ["gen_paper_fashion_large",
                                  "gen_paper_fashion_large_snake"])
def test_chi800_is_its_own_experiment(main):
    # Its own name: the cluster queue keeps one plan per (name, hash), so a
    # shared name lets one submission overwrite the other's plan.
    assert _load(main + "_chi800").compute_hash() != _load(main).compute_hash()
