"""The notebooks' shared logic: context loading, point lookup, comparisons."""

from pathlib import Path

import pandas as pd
import pytest
import yaml

from src.generative.config import ExperimentConfig, Point
from src.generative.notebook import (load_context, pick, point_from_npz,
                                     resolve_comparison)
from src.generative.runner import run
from tests.generative.test_config import body


@pytest.fixture(scope="module")
def paths(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("nb")
    db, res = tmp / "g.db", tmp / "res"
    main = body(**{"grid.n_patterns": [6, 9]})
    dense = body(**{"model.type": "dense_am", "grid.n_patterns": [6]})
    dense["name"] = "t_dense"
    dense["grid"]["chi_maxs"], dense["grid"]["cutoffs"] = [None], [None]
    out = {"db": str(db), "results": str(res)}
    for key, d in (("config", main), ("reference", dense)):
        path = tmp / f"{key}.yaml"
        path.write_text(yaml.safe_dump(d))
        out[key] = str(path)
        run(ExperimentConfig.from_dict(d), db_path=str(db),
            results_dir=str(res))
    return out


def test_context_holds_the_experiment_and_its_reference(paths):
    ctx = load_context(paths["config"], paths["reference"], paths["db"])
    assert len(ctx.df) == 8 and len(ctx.ref) == 2
    assert ctx.side == 4 and len(ctx.permutation) == 16
    assert "gen_knn_vs_real" in ctx.df


def test_a_missing_database_says_how_to_create_it(paths, tmp_path):
    with pytest.raises(FileNotFoundError, match="python -m src.generative"):
        load_context(paths["config"], None, str(tmp_path / "none.db"))


def test_pick_selects_and_explains_a_miss(paths):
    ctx = load_context(paths["config"], None, paths["db"])
    row = pick(ctx.df, beta=0.5, n_patterns=9, chi_max=4, cutoff="none",
               seed=1)
    assert pd.isna(row["cutoff"]) and row["n_patterns"] == 9
    with pytest.raises(ValueError, match="(?i)recorded so far"):
        pick(ctx.df, n_patterns=300)


def test_comparisons_resolve_to_dense_or_an_inherited_grid_point(paths):
    ctx = load_context(paths["config"], paths["reference"], paths["db"])
    point = pick(ctx.df, n_patterns=6, cutoff=1e-3, seed=0)
    label, row, _ = resolve_comparison(ctx, point, "dense")
    assert label == "dense AM" and row["n_patterns"] == 6
    label, row, _ = resolve_comparison(ctx, point, dict(cutoff="none"))
    assert pd.isna(row["cutoff"]) and row["seed"] == 0
    assert label == "chi_max 4, fixed width"
    with pytest.raises(ValueError, match="reference"):
        resolve_comparison(ctx, pick(ctx.df, n_patterns=9), "dense")


def test_the_runner_writes_where_artifact_path_says(paths):
    ctx = load_context(paths["config"], None, paths["db"])
    row = pick(ctx.df, n_patterns=9, cutoff="none", seed=1)
    p = Point(row["beta"], int(row["n_patterns"]), int(row["chi_max"]),
              None, int(row["seed"]))
    assert row["artifact_path"] == ctx.cfg.artifact_path(
        p, row["artifact_path"].split("/t/")[0])


def test_a_point_loads_from_its_npz_without_a_database(paths, tmp_path):
    full = load_context(paths["config"], paths["reference"], paths["db"])
    npz = pick(full.df, n_patterns=6, cutoff=1e-3, seed=1)["artifact_path"]
    results_dir = npz.split("/t/")[0]
    ctx = load_context(paths["config"], paths["reference"],
                       str(tmp_path / "missing.db"), require_db=False)
    assert len(ctx.df) == 0
    point, matches = point_from_npz(ctx, npz)
    assert matches and point["n_patterns"] == 6 and point["cutoff"] == 1e-3
    assert point["artifact_path"] == npz
    label, other, _ = resolve_comparison(ctx, point, dict(cutoff="none"),
                                         results_dir=results_dir)
    assert pd.isna(other["cutoff"]) and Path(other["artifact_path"]).is_file()
    label, other, _ = resolve_comparison(ctx, point, "dense",
                                         results_dir=results_dir)
    assert label == "dense AM" and Path(other["artifact_path"]).is_file()


def test_an_npz_row_carries_metrics_once_recorded(paths):
    ctx = load_context(paths["config"], None, paths["db"])
    npz = pick(ctx.df, n_patterns=6, seed=0)["artifact_path"]
    point, _ = point_from_npz(ctx, npz)
    assert point["gen_converged_frac"] is not None


def test_an_npz_from_another_config_is_flagged(paths, tmp_path):
    ctx = load_context(paths["config"], None, paths["db"])
    npz = pick(ctx.df, n_patterns=6, seed=0)["artifact_path"]
    foreign = tmp_path / "other" / "abcdef123456" / Path(npz).name
    foreign.parent.mkdir(parents=True)
    foreign.write_bytes(Path(npz).read_bytes())
    _, matches = point_from_npz(ctx, str(foreign))
    assert not matches


def test_load_point_artifact_finds_the_file_or_returns_none(paths):
    from src.generative.notebook import load_point_artifact
    cfg = ExperimentConfig.from_yaml(str(paths["config"]))
    point = cfg.points()[0]
    artifact = load_point_artifact(cfg, point, str(paths["results"]))
    assert artifact is not None and "samples" in artifact
    missing = point._replace(seed=999)
    assert load_point_artifact(cfg, missing, str(paths["results"])) is None


def test_rebuild_model_reproduces_the_recorded_samples(paths, tmp_path):
    from src.dynamics.descent import descend
    from src.generative.data import draw_starts, load_group
    from src.generative.notebook import load_point_artifact, rebuild_model
    for key in ("config", "reference"):
        cfg = ExperimentConfig.from_yaml(paths[key])
        point = cfg.points()[-1]
        data = load_group(cfg, point.n_patterns, point.seed)
        model, order = rebuild_model(cfg, point, data, cache_dir=tmp_path,
                                     results_dir=paths["results"])
        batch = descend.run_batch(model, draw_starts(cfg, point.seed),
                                  max_sweeps=cfg.descent.max_sweeps,
                                  order=order)
        recorded = load_point_artifact(cfg, point, paths["results"])
        assert (batch.states == recorded["samples"]).all()
    # without a checkpoint, the older pickle cache still works
    from src.generative import checkpoint
    cfg = ExperimentConfig.from_yaml(paths["config"])
    point = cfg.points()[-1]
    Path(checkpoint.path(cfg, point, paths["results"])).unlink()
    data = load_group(cfg, point.n_patterns, point.seed)
    first, _ = rebuild_model(cfg, point, data, cache_dir=tmp_path,
                             results_dir=paths["results"])
    assert len(list(tmp_path.rglob("*.pkl"))) == 1
    again, _ = rebuild_model(cfg, point, None, cache_dir=tmp_path,
                             results_dir=paths["results"])
    assert list(again.bond_dims()) == list(first.bond_dims())


@pytest.mark.parametrize("model_type", ["energy_mps", "dense_am"])
def test_a_weighted_model_rebuilds_with_its_weights(tmp_path, model_type):
    """Samples, minima and their dominant classes all come from the
    weighted energy."""
    import numpy as np
    from src.dynamics.descent import descend
    from src.energy.pattern_weights import memory_log_terms
    from src.generative.data import draw_starts, load_group
    from src.generative.notebook import load_point_artifact, rebuild_model
    from src.metrics.attractors import label_mixture
    d = body(**{"model.type": model_type, "model.weight_alpha": 1.0,
                "grid.betas": [0.1]})
    if model_type == "dense_am":
        d["grid"]["chi_maxs"], d["grid"]["cutoffs"] = [None], [None]
    cfg = ExperimentConfig.from_dict(d)
    run(cfg, db_path=str(tmp_path / "g.db"), results_dir=str(tmp_path / "r"))
    point = cfg.points()[0]
    data = load_group(cfg, point.n_patterns, point.seed)
    model, order = rebuild_model(cfg, point, data,
                                 results_dir=str(tmp_path / "r"))
    recorded = load_point_artifact(cfg, point, str(tmp_path / "r"))
    np.testing.assert_allclose(np.exp(model.log_weights), recorded["w"])
    batch = descend.run_batch(model, draw_starts(cfg, point.seed),
                              max_sweeps=cfg.descent.max_sweeps, order=order)
    assert (batch.states == recorded["samples"]).all()
    spurious = recorded["minima"][recorded["kinds"] == "spurious"]
    if len(spurious):
        from src.energy.separation import Exponential
        expected = label_mixture(
            data.patterns, data.labels, Exponential(beta=point.beta),
            spurious, log_weights=memory_log_terms(
                data.patterns, point.beta, spurious, model.log_weights))
        np.testing.assert_array_equal(recorded["dominant"],
                                      expected["dominant"])


def test_a_reference_with_another_energy_is_refused(paths, tmp_path):
    from src.generative.notebook import summary
    assert "weight_alpha" not in summary(
        load_context(paths["config"], paths["reference"], paths["db"]))
    weighted = yaml.safe_load(Path(paths["config"]).read_text())
    weighted["model"]["weight_alpha"] = 1.0
    path = tmp_path / "weighted.yaml"
    path.write_text(yaml.safe_dump(weighted))
    with pytest.raises(ValueError, match="weight_alpha"):
        load_context(str(path), paths["reference"], paths["db"])


def test_describe_names_only_the_fields_that_differ():
    from src.generative.notebook import describe
    a = pd.Series(dict(beta=0.1, n_patterns=8000, chi_max=200, cutoff=1e-5,
                       seed=1))
    assert describe(a) == "chi_max 200, cutoff 1e-05"
    assert describe(a, versus=a) == "chi_max 200, cutoff 1e-05"
    b = a.copy()
    b["beta"], b["seed"], b["cutoff"] = 0.2, 0, float("nan")
    assert describe(b, versus=a) == "beta 0.2, seed 0, chi_max 200, fixed width"
    assert describe(a, versus=b) == "beta 0.1, seed 1, chi_max 200, cutoff 1e-05"


@pytest.fixture(scope="module")
def sweep_paths(tmp_path_factory):
    """alpha 0 and 1 MPS experiments, a dense twin for alpha 1 only, and an
    alpha-0 row at chi_max 5, outside the config's grid of [4]."""
    tmp = tmp_path_factory.mktemp("sweep")
    db, res = tmp / "g.db", tmp / "res"
    out = {"db": str(db), "configs": [], "references": []}
    for alpha in (0.0, 1.0):
        d = body(**{"model.weight_alpha": alpha})
        d["name"] = f"t_alpha{alpha:g}"
        path = tmp / f"mps{alpha:g}.yaml"
        path.write_text(yaml.safe_dump(d))
        out["configs"].append(str(path))
        run(ExperimentConfig.from_dict(d), db_path=str(db),
            results_dir=str(res))
        dense = body(**{"model.type": "dense_am", "model.weight_alpha": alpha})
        dense["name"] = f"t_dense_alpha{alpha:g}"
        dense["grid"]["chi_maxs"], dense["grid"]["cutoffs"] = [None], [None]
        path = tmp / f"dense{alpha:g}.yaml"
        path.write_text(yaml.safe_dump(dense))
        out["references"].append(str(path))
        if alpha:
            run(ExperimentConfig.from_dict(dense), db_path=str(db),
                results_dir=str(res))
    # The hash ignores the grid: a wider run lands in the alpha-0 experiment.
    wider = body(**{"grid.chi_maxs": [5], "grid.cutoffs": [None]})
    wider["name"] = "t_alpha0"
    run(ExperimentConfig.from_dict(wider), db_path=str(db),
        results_dir=str(res))
    return out


def test_a_sweep_tags_every_row_with_its_alpha(sweep_paths):
    from src.generative.notebook import load_sweep
    sweep = load_sweep(sweep_paths["configs"], sweep_paths["references"],
                       sweep_paths["db"])
    assert sweep.alphas == [0.0, 1.0]
    assert sorted(sweep.df["alpha"].unique()) == [0.0, 1.0]
    assert sorted(sweep.ref["alpha"].unique()) == [1.0]
    assert "gen_knn_vs_real" in sweep.df and "gen_knn_vs_real" in sweep.ref


def test_a_sweep_keeps_only_each_configs_grid(sweep_paths):
    """Rows of an older, wider grid under the same hash would bias one
    alpha's averages; the sweep compares the configs' grids only."""
    from src.generative.notebook import load_sweep
    sweep = load_sweep(sweep_paths["configs"], sweep_paths["references"],
                       sweep_paths["db"])
    assert set(sweep.df["chi_max"]) == {4}
    assert (sweep.df.groupby("alpha").size() == 4).all()


def test_a_sweep_summary_names_what_is_missing(sweep_paths):
    from src.generative.notebook import load_sweep
    sweep = load_sweep(sweep_paths["configs"], sweep_paths["references"],
                       sweep_paths["db"])
    text = sweep.summary()
    assert "alpha 0: t_alpha0 4 done of 4" in text
    assert "t_dense_alpha0 0 done" in text
    assert "t_dense_alpha1 2 done" in text


def test_a_sweep_rejects_mismatched_alphas(sweep_paths):
    from src.generative.notebook import load_sweep
    with pytest.raises(ValueError, match="weight_alpha"):
        load_sweep(sweep_paths["configs"], sweep_paths["references"][::-1],
                   sweep_paths["db"])


def test_sweep_samples_lines_up_every_alpha_on_the_same_noise(sweep_paths):
    """One column per model, in sweep order, each from the point's artifact;
    a dense twin without runs is left out rather than shown blank."""
    from src.generative.data import draw_starts
    from src.generative.notebook import load_sweep, sweep_samples
    sweep = load_sweep(sweep_paths["configs"], sweep_paths["references"],
                       sweep_paths["db"])
    results = str(Path(sweep_paths["db"]).parent / "res")
    columns = sweep_samples(sweep, beta=0.5, k=6, chi_max=4, cutoff=1e-3,
                            seed=1, results_dir=results)
    assert list(columns) == ["noise", "alpha 0", "alpha 1", "dense, alpha 1"]
    cfg = sweep.contexts[0].cfg
    assert (columns["noise"] == draw_starts(cfg, 1)).all()
    assert all(v.shape == (cfg.generation.n_samples, cfg.data.n_neurons)
               for v in columns.values())
