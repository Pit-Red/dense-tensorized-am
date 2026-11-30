import pytest

from src.generative.config import ExperimentConfig
from src.generative.disjoint import DISJOINT_PAIRS


@pytest.mark.parametrize("label", sorted(DISJOINT_PAIRS))
def test_b_differs_from_a_only_in_subset_and_grid(label):
    a_path, b_path = DISJOINT_PAIRS[label]
    a, b = (ExperimentConfig.from_yaml(p).to_dict() for p in (a_path, b_path))
    assert b["data"].pop("subset") == "second"
    a["data"].pop("subset", None)
    for d in (a, b):
        d.pop("grid")
        d.pop("name")
    assert a == b


@pytest.mark.parametrize("label, prefix", [
    ("snake column", "95df7059a64f"), ("snake row", "b41abd7d7a70"),
    ("snake row dense", "7dbda020c964"),
    ("snake column dense", "de20436cc358")])
def test_a_hashes_are_the_finished_runs(label, prefix):
    a = ExperimentConfig.from_yaml(DISJOINT_PAIRS[label][0])
    assert a.compute_hash()[:12] == prefix


@pytest.mark.parametrize("label", ["snake row", "snake column"])
def test_b_grid_is_the_spec_grid(label):
    # chi 800 (~100 GB) is its own experiment, run by bigger workers. NOT the
    # same name: the cluster queue keeps one plan per (name, hash), so a shared
    # name lets one submission overwrite the other's plan.
    path = DISJOINT_PAIRS[label][1]
    main, big = (ExperimentConfig.from_yaml(p)
                 for p in (path, path.replace(".yaml", "_chi800.yaml")))
    assert big.name == main.name + "_chi800"
    m, b = main.to_dict(), big.to_dict()
    for d in (m, b):
        d.pop("grid")
        d.pop("name")
    assert m == b
    chis = []
    for g in (main.grid, big.grid):
        assert (g.betas, g.n_patterns, g.seeds, g.checkpoint_seeds) == (
            [0.25], [1000, 2000, 4000, 8000], [0, 1, 2, 3, 4], [0])
        chis += g.chi_maxs
    assert chis == [10, 20, 40, 80, 100, 120, 140, 160, 180, 200, 400, 800]
