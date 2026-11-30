"""Record the binary pipeline's outputs before the circle-energy change.

Run once, before any source change:
    .venv/bin/python -m tests.generative.make_binary_baseline
test_binary_regression compares later runs against what this writes.
"""

import json
import os
import sys
import tempfile

import numpy as np
import pandas as pd

from src.generative.config import ExperimentConfig
from src.generative.evaluate import METRICS
from src.generative.results import load_artifact, load_points
from src.generative.runner import run
from tests.generative.test_config import body

FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures",
                       "binary_baseline")
TIMINGS = ("init_s", "build_s", "descend_s", "eval_s")


def configs():
    """A synthetic energy-MPS experiment and its dense reference."""
    mps = ExperimentConfig.from_dict(body(**{"grid.n_patterns": [6, 9]}))
    d = body(**{"model.type": "dense_am", "grid.n_patterns": [6, 9]})
    d["name"] = "t_dense"
    d["grid"]["chi_maxs"], d["grid"]["cutoffs"] = [None], [None]
    return [mps, ExperimentConfig.from_dict(d)]


def snapshot(tmp_dir):
    """Run both configs into tmp_dir; return their fields and artifacts."""
    db = os.path.join(tmp_dir, "g.db")
    res = os.path.join(tmp_dir, "res")
    fields, arrays = {}, {}
    for cfg in configs():
        run(cfg, db_path=db, results_dir=res)
        for _, row in load_points(db, name=cfg.name).iterrows():
            key = f"{cfg.name}/{os.path.basename(row.artifact_path)[:-4]}"
            fields[key] = {m: (None if pd.isna(row[m]) else float(row[m]))
                           for m in METRICS
                           if m not in TIMINGS and m in row}
            for name, value in load_artifact(row.artifact_path).items():
                arrays[f"{key}/{name}"] = value
    return fields, arrays


def main():
    with tempfile.TemporaryDirectory() as tmp:
        fields, arrays = snapshot(tmp)
    os.makedirs(os.path.dirname(FIXTURE), exist_ok=True)
    with open(FIXTURE + ".json", "w") as handle:
        json.dump(fields, handle, indent=1, sort_keys=True)
    np.savez(FIXTURE + ".npz", **arrays)
    print(f"recorded {len(fields)} points, {len(arrays)} arrays",
          file=sys.stderr)


if __name__ == "__main__":
    main()
