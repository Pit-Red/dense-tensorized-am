import numpy as np

from src.generative import energies
from src.generative.config import ExperimentConfig
from src.generative.data import draw_starts, load_group
from src.generative.landscape import free_energy
from src.generative.runner import run
from tests.generative.test_config import body


def test_point_energies_scores_every_group_under_the_points_model(tmp_path):
    res = str(tmp_path / "res")
    cfg = ExperimentConfig.from_dict(body(**{"grid.chi_maxs": [64],
                                             "grid.cutoffs": [None]}))
    run(cfg, db_path=str(tmp_path / "g.db"), results_dir=res)
    point = cfg.points()[0]
    e = energies.point_energies(cfg, point, results_dir=res)
    assert set(e) == {"stored", "held-out", "noise", "generated"}
    group = load_group(cfg, point.n_patterns, point.seed)
    # chi above the exact rank, no cutoff: the MPS energy is the dense one.
    assert np.allclose(e["stored"],
                       free_energy(group.patterns, point.beta, group.patterns))
    assert np.allclose(e["noise"], free_energy(
        group.patterns, point.beta, draw_starts(cfg, point.seed)))


def test_main_writes_one_npz_per_point(tmp_path):
    res = str(tmp_path / "res")
    d = body(**{"grid.cutoffs": [None], "grid.seeds": [0]})
    cfg = ExperimentConfig.from_dict(d)
    run(cfg, db_path=str(tmp_path / "g.db"), results_dir=res)
    path = tmp_path / "c.yaml"
    import yaml
    path.write_text(yaml.safe_dump(d))
    out = tmp_path / "out"
    energies.main([str(path), "--beta", "0.5", "--k", "6", "--chi", "4",
                   "--cutoff", "none", "--seed", "0", "--results", res,
                   "--out", str(out)])
    files = list(out.rglob("*.npz"))
    assert len(files) == 1
    with np.load(files[0]) as z:
        assert {"stored", "held-out", "noise", "generated"} <= set(z.files)
