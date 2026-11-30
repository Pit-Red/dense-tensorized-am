import numpy as np
import yaml

from src.generative import landscape_shift as LS
from src.generative.config import ExperimentConfig
from src.generative.runner import run
from tests.generative.test_config import body

GROUPS = ("stored", "held-out", "noise", "generated")


def _configs(tmp_path):
    """A tiny MPS config (chi above the exact rank, no cutoff) and its
    dense twin, both run."""
    mps = body(**{"grid.chi_maxs": [64], "grid.cutoffs": [None],
                  "grid.seeds": [0]})
    dense = body(**{"model.type": "dense_am", "grid.chi_maxs": [None],
                    "grid.cutoffs": [None], "grid.seeds": [0]})
    dense["name"] = "t_dense"
    res = str(tmp_path / "res")
    cfgs = []
    for d, name in ((mps, "m.yaml"), (dense, "d.yaml")):
        cfg = ExperimentConfig.from_dict(d)
        run(cfg, db_path=str(tmp_path / "g.db"), results_dir=res)
        (tmp_path / name).write_text(yaml.safe_dump(d))
        cfgs.append(cfg)
    return (*cfgs, res)


def test_untruncated_mps_shifts_nothing(tmp_path):
    mps, dense, res = _configs(tmp_path)
    point = mps.points()[0]
    out = LS.point_fields(mps, dense, point, grid_n=7, results_dir=res)
    assert out["F_dense_grid"].shape == out["F_mps_grid"].shape == (7, 7)
    np.testing.assert_allclose(out["F_mps_grid"], out["F_dense_grid"],
                               atol=1e-8)
    for g in GROUPS:
        np.testing.assert_allclose(out[f"F_mps_{g}"], out[f"F_dense_{g}"],
                                   atol=1e-8)
        if g != "noise":
            assert out[f"coords_{g}"].shape == (len(out[f"F_mps_{g}"]), 2)
    assert out["components"].shape == (2, mps.data.n_neurons)
    # The grid covers the stored digits' projections.
    xs, ys, c = out["xs"], out["ys"], out["coords_stored"]
    assert xs[0] <= c[:, 0].min() and c[:, 0].max() <= xs[-1]
    assert ys[0] <= c[:, 1].min() and c[:, 1].max() <= ys[-1]


def test_main_writes_one_npz_with_every_field(tmp_path):
    _, _, res = _configs(tmp_path)
    out = tmp_path / "out"
    LS.main([str(tmp_path / "m.yaml"), str(tmp_path / "d.yaml"),
             "--beta", "0.5", "--k", "6", "--chi", "64", "--cutoff", "none",
             "--seed", "0", "--grid-n", "5", "--results", res,
             "--out", str(out)])
    files = list(out.rglob("*.npz"))
    assert len(files) == 1
    with np.load(files[0]) as z:
        assert {"xs", "ys", "F_dense_grid", "F_mps_grid", "mean",
                "components", "explained", "coords_stored",
                "F_mps_generated", "F_dense_held-out"} <= set(z.files)
