from pathlib import Path

from src.generative.config import ExperimentConfig
from src.generative.results import load_artifact, load_points
from src.generative.runner import run
from tests.generative.test_config import body


def test_points_load_into_a_frame_with_artifacts(tmp_path):
    db = str(tmp_path / "g.db")
    run(ExperimentConfig.from_dict(body()), db_path=db,
        results_dir=str(tmp_path / "res"))
    frame = load_points(db, name="t")
    assert len(frame) == 4
    assert {"beta", "cutoff", "gen_memorised_frac", "name"} <= set(frame)
    artifact = load_artifact(frame.artifact_path.iloc[0])
    assert artifact["samples"].shape == (5, 16)


def test_every_shipped_config_loads():
    for path in sorted(Path("configs").glob("*.yaml")):
        ExperimentConfig.from_yaml(str(path))


def test_a_name_loads_its_latest_experiment_only(tmp_path):
    db, res = str(tmp_path / "g.db"), str(tmp_path / "res")
    run(ExperimentConfig.from_dict(body()), db_path=db, results_dir=res)
    newer = ExperimentConfig.from_dict(body(**{"descent.max_sweeps": 11}))
    run(newer, db_path=db, results_dir=res)
    frame = load_points(db, name="t")
    assert len(frame) == 4
    assert set(frame.hash) == {newer.compute_hash()}
    assert len(load_points(db, name="t", latest=False)) == 8
