"""The circle pipeline on real grey MNIST, tiny: runner, store, notebooks."""

import matplotlib

matplotlib.use("Agg")

from pathlib import Path

import numpy as np
import pytest
import yaml

from src.generative import plots
from src.generative.config import ExperimentConfig
from src.generative.notebook import load_context, pick
from src.generative.results import load_artifact
from src.generative.runner import run
from src.patterns.mnist import mnist_patterns

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module", autouse=True)
def mnist_available():
    try:
        mnist_patterns(2, n_neurons=49)
    except Exception as exc:                       # noqa: BLE001
        pytest.skip(f"MNIST unavailable: {exc}")


def tiny_grey():
    return {
        "name": "t_grey_mnist",
        "data": {"source": "mnist", "n_neurons": 196, "grey": True},
        "model": {"type": "energy_mps", "ordering": "snake", "n_sweeps": 3,
                  "states": "circle"},
        "descent": {"max_sweeps": 60},
        "generation": {"n_samples": 10, "readout_size": 50, "readout_k": 5,
                       "cluster_k_max": 5, "memory_tol": 0.005},
        "grid": {"betas": [0.5], "n_patterns": [20], "chi_maxs": [8],
                 "cutoffs": [None, 1e-3], "seeds": [0]},
    }


def test_grey_mnist_runs_and_loads_in_the_notebook_helpers(tmp_path):
    path = tmp_path / "grey.yaml"
    path.write_text(yaml.safe_dump(tiny_grey()))
    db, res = str(tmp_path / "g.db"), str(tmp_path / "res")
    counts = run(ExperimentConfig.from_yaml(str(path)), db_path=db,
                 results_dir=res)
    assert counts == {"done": 2, "failed": 0, "skipped": 0}
    ctx = load_context(str(path), db=db)
    assert len(ctx.df) == 2 and ctx.side == 14
    point = pick(ctx.df, cutoff="none")
    artifact = load_artifact(point["artifact_path"])
    assert len(np.unique(artifact["samples"])) > 2
    plots.sample_gallery(artifact["samples"].astype(float), ctx.side, n=4)


def test_the_circle_config_parses_and_is_its_own_experiment():
    circle = ExperimentConfig.from_yaml(
        str(ROOT / "configs/gen_paper_circle_large.yaml"))
    assert circle.model.states == "circle"
    assert circle.compute_hash() != ExperimentConfig.from_yaml(
        str(ROOT / "configs/gen_paper_mnist_large.yaml")).compute_hash()
