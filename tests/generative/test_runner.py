import sqlite3

from src.generative.config import ExperimentConfig
from src.generative.runner import run
from tests.generative.test_config import body

AXES_AND_METRICS = ("beta, n_patterns, chi_max, cutoff, seed, status, "
                    "n_params, max_bond, gen_converged_frac, attr_n_minima")


def rows(db):
    return sqlite3.connect(db).execute(
        f"SELECT {AXES_AND_METRICS} FROM points ORDER BY beta, n_patterns, "
        "seed, chi_max, cutoff").fetchall()


def test_a_tiny_run_fills_every_point(tmp_path):
    cfg = ExperimentConfig.from_dict(body())
    db = str(tmp_path / "g.db")
    summary = run(cfg, db_path=db, results_dir=str(tmp_path / "res"))
    assert summary == {"done": 4, "failed": 0, "skipped": 0}
    got = rows(db)
    assert len(got) == 4 and all(r[5] == "done" for r in got)
    assert all(r[6] is not None and r[8] is not None for r in got)
    assert len(list((tmp_path / "res" / "t").glob("*/*.npz"))) == 4


def test_a_rerun_skips_finished_points(tmp_path):
    cfg = ExperimentConfig.from_dict(body())
    db, res = str(tmp_path / "g.db"), str(tmp_path / "res")
    run(cfg, db_path=db, results_dir=res)
    assert run(cfg, db_path=db, results_dir=res) == \
        {"done": 0, "failed": 0, "skipped": 4}
    wider = ExperimentConfig.from_dict(body(**{"grid.seeds": [0, 1, 2]}))
    assert run(wider, db_path=db, results_dir=res)["done"] == 2


def test_two_workers_give_the_same_rows(tmp_path):
    cfg = ExperimentConfig.from_dict(body())
    run(cfg, db_path=str(tmp_path / "a.db"), results_dir=str(tmp_path / "a"))
    run(cfg, db_path=str(tmp_path / "b.db"), results_dir=str(tmp_path / "b"),
        workers=2)
    assert rows(str(tmp_path / "a.db")) == rows(str(tmp_path / "b.db"))


def test_the_dense_reference_runs(tmp_path):
    d = body(**{"model.type": "dense_am"})
    d["grid"]["chi_maxs"], d["grid"]["cutoffs"] = [None], [None]
    summary = run(ExperimentConfig.from_dict(d),
                  db_path=str(tmp_path / "g.db"),
                  results_dir=str(tmp_path / "res"))
    assert summary["done"] == 2


def test_a_failing_group_is_recorded_and_the_sweep_continues(tmp_path,
                                                             monkeypatch):
    import src.generative.runner as runner
    original = runner.load_group

    def flaky(cfg, n_patterns, seed):
        if seed == 1:
            raise RuntimeError("no data for seed 1")
        return original(cfg, n_patterns, seed)

    monkeypatch.setattr(runner, "load_group", flaky)
    db = str(tmp_path / "g.db")
    summary = run(ExperimentConfig.from_dict(body()), db_path=db,
                  results_dir=str(tmp_path / "res"))
    assert summary == {"done": 2, "failed": 2, "skipped": 0}
    errors = sqlite3.connect(db).execute(
        "SELECT error FROM points WHERE status = 'failed'").fetchall()
    assert all("no data for seed 1" in e[0] for e in errors)


def test_two_configs_with_one_name_keep_separate_artifacts(tmp_path):
    db, res = str(tmp_path / "g.db"), str(tmp_path / "res")
    run(ExperimentConfig.from_dict(body()), db_path=db, results_dir=res)
    run(ExperimentConfig.from_dict(body(**{"descent.max_sweeps": 11})),
        db_path=db, results_dir=res)
    paths = [r[0] for r in sqlite3.connect(db).execute(
        "SELECT artifact_path FROM points")]
    assert len(paths) == 8 and len(set(paths)) == 8


def test_verbose_runs_report_the_plan_each_point_and_the_eta(tmp_path,
                                                             capsys):
    cfg = ExperimentConfig.from_dict(body())
    run(cfg, db_path=str(tmp_path / "g.db"), results_dir=str(tmp_path / "r"),
        verbose=True)
    out = capsys.readouterr().out
    assert "4 points to run in 2 groups" in out
    assert "init chi_max=4" in out
    assert "beta0.5_K6_chi4_cutnone_seed0 done" in out
    assert "group 2/2" in out and "ETA" in out
    assert "finished" in out


def test_runs_are_quiet_by_default(tmp_path, capsys):
    run(ExperimentConfig.from_dict(body()), db_path=str(tmp_path / "g.db"),
        results_dir=str(tmp_path / "r"))
    assert capsys.readouterr().out == ""


def test_the_duration_format():
    from src.generative.runner import format_duration
    assert format_duration(35.2) == "35s"
    assert format_duration(252) == "4m12s"
    assert format_duration(3720) == "1h02m"


import numpy as np
import pytest

from src.generative.config import ExperimentConfig
from src.generative.results import load_artifact, load_points
from src.generative.runner import run
from tests.generative.test_config import body


def circle_body(**overrides):
    d = body(**{"model.states": "circle", "generation.memory_tol": 0.005,
                "descent.max_sweeps": 100, **overrides})
    d["name"] = "t_circle"
    return d


def dense_circle_body():
    d = circle_body(**{"model.type": "dense_am"})
    d["name"] = "t_circle_dense"
    d["grid"]["chi_maxs"], d["grid"]["cutoffs"] = [None], [None]
    return d


def test_circle_experiments_run_end_to_end(tmp_path):
    db, res = str(tmp_path / "g.db"), str(tmp_path / "res")
    for d in (circle_body(), dense_circle_body()):
        cfg = ExperimentConfig.from_dict(d)
        counts = run(cfg, db_path=db, results_dir=res)
        assert counts["failed"] == 0 and counts["done"] == len(cfg.points())
        rows = load_points(db, name=cfg.name)
        assert (rows["gen_contrast"] > 0).all()
        assert (rows["gen_contrast"] <= 1).all()
        artifact = load_artifact(rows.artifact_path.iloc[0])
        assert artifact["samples"].dtype == np.float16
        assert np.abs(artifact["minima"]).max() <= 1.0


def test_uniform_starts_run(tmp_path):
    cfg = ExperimentConfig.from_dict(
        circle_body(**{"generation.starts": "uniform"}))
    counts = run(cfg, db_path=str(tmp_path / "g.db"),
                 results_dir=str(tmp_path / "res"))
    assert counts["failed"] == 0


def test_unconverged_circle_samples_leave_metrics_null(tmp_path):
    cfg = ExperimentConfig.from_dict(
        circle_body(**{"descent.max_sweeps": 1}))
    db = str(tmp_path / "g.db")
    counts = run(cfg, db_path=db, results_dir=str(tmp_path / "res"))
    assert counts["failed"] == 0
    rows = load_points(db, name=cfg.name)
    unconverged = rows[rows["gen_converged_frac"] == 0]
    assert unconverged["gen_memorised_frac"].isna().all()


def test_binary_experiments_record_no_contrast(tmp_path):
    cfg = ExperimentConfig.from_dict(body())
    db = str(tmp_path / "g.db")
    run(cfg, db_path=db, results_dir=str(tmp_path / "res"))
    assert load_points(db, name=cfg.name)["gen_contrast"].isna().all()


def _weighted_run(tmp_path, alpha, **overrides):
    if alpha is not None:
        overrides["model.weight_alpha"] = alpha
    d = body(**overrides)
    if d["model"]["type"] == "dense_am":
        d["grid"]["chi_maxs"], d["grid"]["cutoffs"] = [None], [None]
    tmp_path.mkdir(parents=True, exist_ok=True)
    db, res = str(tmp_path / f"{alpha}.db"), str(tmp_path / "res")
    run(ExperimentConfig.from_dict(d), db_path=db, results_dir=res)
    frame = load_points(db, name="t").sort_values(["seed", "cutoff"])
    return [load_artifact(p) for p in frame.artifact_path]


def test_alpha_zero_reproduces_the_unweighted_samples(tmp_path):
    plain = _weighted_run(tmp_path / "a", None)
    off = _weighted_run(tmp_path / "b", 0.0)
    for x, y in zip(plain, off):
        np.testing.assert_array_equal(x["samples"], y["samples"])
        assert "w" not in y


@pytest.mark.parametrize("model_type", ["energy_mps", "dense_am"])
def test_weighted_runs_save_their_weights(tmp_path, model_type):
    for artifact in _weighted_run(tmp_path, 0.5,
                                  **{"model.type": model_type}):
        assert artifact["w"].shape == artifact["log_rho"].shape == (6,)
        assert artifact["w"].mean() == pytest.approx(1.0)
