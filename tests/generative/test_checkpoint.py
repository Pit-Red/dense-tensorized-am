"""MPS checkpoints: the trained train saved beside its point's artifact."""

from pathlib import Path

import numpy as np
import pytest

import src.generative.runner as runner
from src.generative import checkpoint
from src.generative.config import ExperimentConfig
from src.generative.data import load_group
from src.generative.notebook import rebuild_model
from src.generative.runner import build_model, make_init, model_weights, run
from tests.generative.test_config import body


def _built(**overrides):
    cfg = ExperimentConfig.from_dict(body(**overrides))
    point = cfg.points()[-1]
    data = load_group(cfg, point.n_patterns, point.seed)
    weights = model_weights(cfg, data, point)
    model, _ = build_model(cfg, point, data, make_init(cfg, data, point),
                           weights)
    return cfg, point, data, model


@pytest.mark.parametrize("overrides", [{}, {"model.weight_alpha": 1.0},
                                       {"model.states": "circle"}])
def test_a_loaded_checkpoint_is_the_saved_model(tmp_path, overrides):
    cfg, point, data, model = _built(**overrides)
    path = tmp_path / "m.npz"
    checkpoint.save(model, path, cfg=cfg, point=point)
    back = checkpoint.load(path, data.patterns, cfg=cfg, point=point)
    assert type(back) is type(model)
    assert back.bond_dims() == model.bond_dims()
    for a, b in zip(back.train.sites, model.train.sites):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(back.entropy(), model.entropy())
    assert back.relative_error() == model.relative_error()
    states = np.random.default_rng(0).choice([-1.0, 1.0],
                                             size=(4, cfg.data.n_neurons))
    for s in states:
        assert back.log_energy(s) == model.log_energy(s)
    # the dynamics: one sweep from the same starts lands in the same states
    np.testing.assert_array_equal(back.batch_sweep(states.copy())[0],
                                  model.batch_sweep(states.copy())[0])


def test_a_checkpoint_refuses_another_point_or_config(tmp_path):
    cfg, point, data, model = _built()
    path = tmp_path / "m.npz"
    checkpoint.save(model, path, cfg=cfg, point=point)
    with pytest.raises(ValueError, match="point"):
        checkpoint.load(path, data.patterns, cfg=cfg,
                        point=point._replace(seed=7))
    other = ExperimentConfig.from_dict(body(**{"descent.max_sweeps": 11}))
    with pytest.raises(ValueError, match="config"):
        checkpoint.load(path, data.patterns, cfg=other, point=point)
    with pytest.raises(ValueError, match="patterns"):
        checkpoint.load(path, data.patterns[:-1], cfg=cfg, point=point)


def test_the_runner_writes_a_checkpoint_per_mps_point_only(tmp_path):
    """In an mps/ folder: hash12/*.npz stays the artifacts alone."""
    db, res = str(tmp_path / "g.db"), str(tmp_path / "res")
    cfg = ExperimentConfig.from_dict(body())
    run(cfg, db_path=db, results_dir=res)
    for point in cfg.points():
        assert Path(checkpoint.path(cfg, point, res)).is_file()
    d = body(**{"model.type": "dense_am"})
    d["name"] = "t_dense"
    d["grid"]["chi_maxs"], d["grid"]["cutoffs"] = [None], [None]
    dense = ExperimentConfig.from_dict(d)
    run(dense, db_path=db, results_dir=res)
    assert not list(Path(res, "t_dense").rglob("mps"))


def test_checkpoint_seeds_limits_which_points_save_their_train(tmp_path):
    db, res = str(tmp_path / "g.db"), str(tmp_path / "res")
    cfg = ExperimentConfig.from_dict(body(**{"grid.checkpoint_seeds": [0]}))
    assert run(cfg, db_path=db, results_dir=res)["done"] == 4
    for point in cfg.points():
        assert Path(checkpoint.path(cfg, point, res)).is_file() == \
            (point.seed == 0)


def test_rebuild_model_loads_the_checkpoint_instead_of_building(
        tmp_path, monkeypatch):
    db, res = str(tmp_path / "g.db"), str(tmp_path / "res")
    cfg = ExperimentConfig.from_dict(body(**{"model.weight_alpha": 1.0}))
    run(cfg, db_path=db, results_dir=res)
    point = cfg.points()[-1]
    data = load_group(cfg, point.n_patterns, point.seed)
    built, _ = build_model(cfg, point, data, make_init(cfg, data, point),
                           model_weights(cfg, data, point))

    def refuse(*args, **kwargs):
        raise AssertionError("built although a checkpoint exists")
    monkeypatch.setattr(runner, "compress", refuse)
    monkeypatch.setattr(runner, "build_init", refuse)
    model, _ = rebuild_model(cfg, point, data, results_dir=res)
    assert model.bond_dims() == built.bond_dims()


def test_rebuild_model_builds_and_saves_a_missing_checkpoint(tmp_path):
    db, res = str(tmp_path / "g.db"), str(tmp_path / "res")
    cfg = ExperimentConfig.from_dict(body())
    run(cfg, db_path=db, results_dir=res)
    point = cfg.points()[0]
    path = Path(checkpoint.path(cfg, point, res))
    path.unlink()
    data = load_group(cfg, point.n_patterns, point.seed)
    model, _ = rebuild_model(cfg, point, data, results_dir=res)
    assert path.is_file()
    assert checkpoint.load(path, data.patterns, cfg=cfg,
                           point=point).bond_dims() == model.bond_dims()


def test_backfill_writes_the_selected_missing_checkpoints(tmp_path,
                                                          monkeypatch):
    """Selected points only; existing checkpoints are kept; one init per
    (beta, K, seed, chi_max), shared by its cutoffs; and every rebuilt
    model matches the bond dimensions its artifact recorded."""
    db, res = str(tmp_path / "g.db"), str(tmp_path / "res")
    cfg = ExperimentConfig.from_dict(body(**{"grid.n_patterns": [6, 9]}))
    run(cfg, db_path=db, results_dir=res)
    for p in Path(res).rglob("mps/*.npz"):
        p.unlink()
    inits = []
    real_init = runner.make_init

    def counting(cfg_, data_, point_):
        inits.append(point_)
        return real_init(cfg_, data_, point_)
    monkeypatch.setattr(runner, "make_init", counting)

    report = checkpoint.backfill(cfg, res, n_patterns=[9])
    selected = [p for p in cfg.points() if p.n_patterns == 9]
    assert sorted(report["written"]) == sorted(p.key() for p in selected)
    assert report["mismatched"] == []
    for p in cfg.points():
        assert Path(checkpoint.path(cfg, p, res)).is_file() == (p in selected)
    # one init per (beta, K, seed, chi_max): 2 seeds here, cutoffs share it
    assert len(inits) == len({(p.beta, p.n_patterns, p.seed, p.chi_max)
                              for p in selected})
    again = checkpoint.backfill(cfg, res, n_patterns=[9])
    assert again["written"] == [] and len(again["skipped"]) == len(selected)


def test_backfill_shards_groups_across_tasks(tmp_path):
    cfg = ExperimentConfig.from_dict(body(**{"grid.n_patterns": [6, 9]}))
    groups = checkpoint.backfill_groups(cfg)
    shards = [checkpoint.backfill_groups(cfg, task=t, tasks=3)
              for t in range(3)]
    assert sorted(sum(shards, [])) == sorted(groups)
    assert all(set(a).isdisjoint(b) for i, a in enumerate(shards)
               for b in shards[i + 1:])


def test_the_selection_options_parse_to_grid_filters():
    assert checkpoint.parse_selection(
        ["--n-patterns", "8000", "--chi-maxs", "100", "200"]) == {
        "betas": None, "n_patterns": [8000], "chi_maxs": [100, 200],
        "cutoffs": None, "seeds": None}
    assert checkpoint.parse_selection([])["n_patterns"] is None
