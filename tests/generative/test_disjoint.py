import numpy as np
import pandas as pd
import pytest

from src.generative.config import ExperimentConfig, Point
from src.generative.disjoint import (agreement, compare, derangement,
                                     pair_point, summarise)
from src.generative.runner import run
from src.patterns.mnist import mnist_patterns
from tests.generative.test_config import body


def spins(rng, n, d):
    return rng.choice([-1.0, 1.0], size=(n, d))


def test_derangement_has_no_fixed_points():
    p = derangement(50, np.random.default_rng(0))
    assert sorted(p) == list(range(50)) and np.all(p != np.arange(50))
    with pytest.raises(ValueError):
        derangement(1, np.random.default_rng(0))


def test_identical_samples_agree_fully():
    x = spins(np.random.default_rng(1), 40, 30)
    r = compare(x, x.copy(), np.random.default_rng(0))
    assert agreement(r["hamming_paired"], r["hamming_unpaired"]) == 1.0
    assert r["identical"].all() and np.isnan(r["embed_paired"]).all()


def test_independent_samples_agree_about_zero():
    rng = np.random.default_rng(2)
    r = compare(spins(rng, 400, 50), spins(rng, 400, 50),
                np.random.default_rng(0))
    assert abs(agreement(r["hamming_paired"], r["hamming_unpaired"])) < 0.05
    assert not r["identical"].any()


def test_embedding_distances_use_the_given_embedding():
    rng = np.random.default_rng(4)
    a, b = spins(rng, 30, 8), spins(rng, 30, 8)
    r = compare(a, b, np.random.default_rng(0), embed=lambda s: s[:, :2])
    np.testing.assert_allclose(r["embed_paired"],
                               np.linalg.norm(a[:, :2] - b[:, :2], axis=1))
    np.testing.assert_allclose(
        r["embed_unpaired"],
        np.linalg.norm(a[:, :2] - b[r["partner"], :2], axis=1))


def test_mismatched_counts_raise():
    rng = np.random.default_rng(3)
    with pytest.raises(ValueError, match="5"):
        compare(spins(rng, 5, 8), spins(rng, 6, 8), rng)


@pytest.fixture(scope="module")
def mnist_available():
    try:
        mnist_patterns(2, n_neurons=49)
    except Exception as exc:                       # noqa: BLE001
        pytest.skip(f"MNIST unavailable: {exc}")


def tiny(subset, name):
    d = body(**{"data.source": "mnist", "data.n_neurons": 49,
                "data.subset": subset, "grid.n_patterns": [10],
                "grid.cutoffs": [None], "grid.seeds": [0],
                "grid.chi_maxs": [4]})
    d["name"] = name
    return ExperimentConfig.from_dict(d)


def test_pair_point_skips_a_missing_artifact(tmp_path, capsys,
                                             mnist_available):
    res = str(tmp_path / "res")
    a, b = tiny("first", "a"), tiny("second", "b")
    run(a, db_path=str(tmp_path / "g.db"), results_dir=res)
    assert pair_point(a, b, a.points()[0], out_dir=str(tmp_path / "out"),
                      results_dir=res) is None
    assert "missing" in capsys.readouterr().out


def test_pair_point_writes_and_summary_is_rebuilt(tmp_path, mnist_available):
    res, out = str(tmp_path / "res"), str(tmp_path / "out")
    a, b = tiny("first", "a"), tiny("second", "b")
    for c in (a, b):
        run(c, db_path=str(tmp_path / "g.db"), results_dir=res)
    point = a.points()[0]
    for _ in range(2):                              # a rerun overwrites
        path = pair_point(a, b, point, out_dir=out, results_dir=res,
                          label="snake row")
    with np.load(path) as z:
        assert {"hamming_paired", "hamming_unpaired", "embed_paired",
                "embed_unpaired", "partner", "identical"} <= set(z.files)
        assert len(z["hamming_paired"]) == a.generation.n_samples
    table = summarise(out)
    assert len(table) == 1
    row = table.iloc[0]
    assert (row.ordering, row.dense, row.K, row.chi, row.seed) == (
        "snake row", False, 10, 4, 0)
    assert -1 <= row.agreement_hamming <= 1
    assert pd.read_csv(f"{out}/summary.csv").shape[0] == 1


def test_pair_point_reads_local_files_only(tmp_path, monkeypatch,
                                           mnist_available):
    # Missing artifacts are skipped, never fetched over ssh one by one.
    from src.generative import remote

    def refuse(*args, **kwargs):
        raise AssertionError("pair_point reached for the cluster")
    monkeypatch.setattr(remote, "fetch_artifact", refuse)
    monkeypatch.chdir(tmp_path)
    a, b = tiny("first", "a"), tiny("second", "b")
    assert pair_point(a, b, a.points()[0], out_dir="out",
                      results_dir="res") is None


def test_a_mismatched_point_is_skipped_not_fatal(tmp_path, capsys,
                                                 mnist_available):
    res = str(tmp_path / "res")
    a = tiny("first", "a")
    d = b_dict = tiny("second", "b").to_dict()
    b_dict["generation"]["n_samples"] = 6
    b = ExperimentConfig.from_dict(d)
    for c in (a, b):
        run(c, db_path=str(tmp_path / "g.db"), results_dir=res)
    assert pair_point(a, b, a.points()[0], out_dir=str(tmp_path / "out"),
                      results_dir=res) is None
    assert "skipped" in capsys.readouterr().out
