"""How compression reshapes the energy over a PCA plane of the stored digits.

For one point, records the exact DenseAM free energy
F = -(1/beta) log sum_mu exp(beta xi^mu . sigma) [Krotov & Hopfield 2016]
and the compressed model's F = -(1/beta) log Psi [Schollwöck 2011,
section 4.1] on the PCA plane [Pearson 1901; Jolliffe 2002]
(src.generative.landscape.pca_plane) and on the stored, held-out, noise
and generated states. The model is read from its checkpoint or rebuilt
(src.generative.notebook.rebuild_model).

    python -m src.generative.landscape_shift MPS_CONFIG DENSE_CONFIG
        --beta 0.25 --k 8000 --chi 200 --cutoff 1e-5 --seed 0
"""

import argparse
from pathlib import Path

import numpy as np

from src.generative import landscape as L
from src.generative.config import ExperimentConfig, Point
from src.generative.data import draw_starts, load_group
from src.generative.notebook import load_point_artifact, rebuild_model

PAD = 0.1      # grid margin beyond the stored digits, as a share of the span


def _samples(cfg, point, results_dir):
    artifact = load_point_artifact(cfg, point, results_dir)
    return None if artifact is None else artifact["samples"].astype(float)


def point_fields(mps_cfg, dense_cfg, point, grid_n=140,
                 results_dir="results/generation"):
    """Every array of one point: plane, grid, both energies on the grid and
    on each group of states, and the groups' plane coordinates."""
    group = load_group(mps_cfg, point.n_patterns, point.seed)
    mps, _ = rebuild_model(mps_cfg, point, group, results_dir=results_dir)
    dense_point = Point(point.beta, point.n_patterns, None, None, point.seed)
    dense, _ = rebuild_model(dense_cfg, dense_point, group,
                             results_dir=results_dir)

    def f_dense(states):
        return L.free_energy(group.patterns, point.beta, states,
                             log_weights=dense.log_weights)

    plane = L.pca_plane(group.patterns)
    stored = plane.project(group.patterns)
    lo, hi = stored.min(axis=0), stored.max(axis=0)
    lo, hi = lo - PAD * (hi - lo), hi + PAD * (hi - lo)
    xs, ys, coords = L.grid((lo[0], hi[0]), (lo[1], hi[1]), grid_n)
    grid_states = L.plane_states(plane, coords)

    states = {"stored": group.patterns, "held-out": group.heldout,
              "noise": draw_starts(mps_cfg, point.seed),
              "generated": _samples(mps_cfg, point, results_dir),
              "generated_dense": _samples(dense_cfg, dense_point,
                                          results_dir)}
    out = {"xs": xs, "ys": ys, "mean": plane.mean,
           "components": plane.components, "explained": plane.explained,
           "F_dense_grid": f_dense(grid_states).reshape(grid_n, grid_n),
           "F_mps_grid": L.mps_free_energy(mps, grid_states).reshape(
               grid_n, grid_n),
           "labels_stored": group.labels}
    for name, s in states.items():
        if s is None:
            continue
        out[f"F_dense_{name}"] = f_dense(s)
        out[f"F_mps_{name}"] = L.mps_free_energy(mps, s)
        if name != "noise":
            out[f"coords_{name}"] = plane.project(s)
    return out


def output_path(cfg, point, out_dir="results/landscape_shift"):
    return (Path(out_dir) / cfg.name / cfg.compute_hash()[:12]
            / f"{point.key()}.npz")


def _number(text):
    return None if text.lower() == "none" else float(text)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("config")
    parser.add_argument("dense_config")
    parser.add_argument("--beta", type=float, required=True)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--chi", type=_number, required=True)
    parser.add_argument("--cutoff", type=_number, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--grid-n", type=int, default=140)
    parser.add_argument("--results", default="results/generation")
    parser.add_argument("--out", default="results/landscape_shift")
    args = parser.parse_args(argv)
    cfg = ExperimentConfig.from_yaml(args.config)
    point = Point(args.beta, args.k, int(args.chi), args.cutoff, args.seed)
    fields = point_fields(cfg, ExperimentConfig.from_yaml(args.dense_config),
                          point, grid_n=args.grid_n, results_dir=args.results)
    path = output_path(cfg, point, args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **fields)
    shift = fields["F_mps_grid"] - fields["F_dense_grid"]
    print(path, f"grid shift median {np.nanmedian(shift):.1f}, "
          f"range [{np.nanmin(shift):.1f}, {np.nanmax(shift):.1f}]")


if __name__ == "__main__":
    main()
