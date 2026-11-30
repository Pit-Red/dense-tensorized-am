import sqlite3

import pytest

from src.generative.config import ExperimentConfig, Point
from src.generative.store import Store
from tests.generative.test_config import body


def test_experiment_ids_are_stable_by_hash(tmp_path):
    store = Store(str(tmp_path / "g.db"))
    cfg = ExperimentConfig.from_dict(body())
    assert store.experiment_id(cfg) == store.experiment_id(cfg)


def test_done_points_and_upsert(tmp_path):
    store = Store(str(tmp_path / "g.db"))
    exp = store.experiment_id(ExperimentConfig.from_dict(body()))
    point = Point(0.5, 6, 4, None, 0)
    store.record(exp, point, "failed", error="boom")
    assert store.done(exp) == set()
    store.record(exp, point, "done", fields={"n_params": 10,
                                             "gen_converged_frac": 1.0})
    assert store.done(exp) == {point}
    rows = sqlite3.connect(str(tmp_path / "g.db")).execute(
        "SELECT status, n_params, error FROM points").fetchall()
    assert rows == [("done", 10, None)]


def test_unknown_metric_fields_are_rejected(tmp_path):
    store = Store(str(tmp_path / "g.db"))
    exp = store.experiment_id(ExperimentConfig.from_dict(body()))
    with pytest.raises(ValueError, match="unknown"):
        store.record(exp, Point(0.5, 6, 4, None, 0), "done",
                     fields={"colour": 1})


import sqlite3

from src.generative.config import ExperimentConfig, Point
from src.generative.store import Store
from tests.generative.test_config import body


def test_an_old_database_gains_new_columns_and_keeps_its_points(tmp_path):
    db = str(tmp_path / "old.db")
    cfg = ExperimentConfig.from_dict(body())
    store = Store(db)
    experiment = store.experiment_id(cfg)
    point = Point(0.5, 6, 4, None, 0)
    store.record(experiment, point, "done", {"gen_converged_frac": 1.0})
    store.close()
    conn = sqlite3.connect(db)                 # make it look pre-migration
    conn.execute("ALTER TABLE points DROP COLUMN gen_contrast")
    conn.commit()
    conn.close()

    store = Store(db)
    assert store.done(store.experiment_id(cfg)) == {point}
    other = Point(0.5, 6, 4, 1e-3, 0)
    store.record(experiment, other, "done", {"gen_contrast": 0.4})
    value = store.conn.execute(
        "SELECT gen_contrast FROM points WHERE cutoff IS NOT NULL"
    ).fetchone()[0]
    assert value == 0.4
    store.close()
