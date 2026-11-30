"""Free energy of stored, held-out, noise and generated states of one point.

F = -(1/beta) log Psi, monotone in E = -Psi / beta [Krotov & Hopfield
2016]; for an EnergyMPS, Psi is the contracted train [Schollwöck 2011,
section 4.1]. The model is read from its checkpoint or rebuilt
(src.generative.notebook.rebuild_model). Large points need ~100 GB, so
this runs on the cluster (cluster/slurm/energies.sbatch):

    python -m src.generative.energies CONFIG --beta 0.25 --k 8000
        --chi 800 --cutoff 1e-5 --seed 0
"""

import argparse
from pathlib import Path

import numpy as np

from src.generative import landscape as L
from src.generative.config import ExperimentConfig, Point
from src.generative.data import draw_starts, load_group
from src.generative.notebook import load_point_artifact, rebuild_model

GROUPS = ("stored", "held-out", "noise", "generated")


def point_energies(cfg, point, results_dir="results/generation"):
    """{group: F per state} under the model of `point`; NaN where Psi <= 0
    (reachable only after truncation). "generated" only if the point's
    artifact exists."""
    group = load_group(cfg, point.n_patterns, point.seed)
    model, _ = rebuild_model(cfg, point, group, results_dir=results_dir)
    if cfg.model.type == "dense_am":
        def F(states):
            return L.free_energy(group.patterns, point.beta, states,
                                 log_weights=model.log_weights)
    else:
        def F(states):
            return L.mps_free_energy(model, states)
    out = {"stored": F(group.patterns), "held-out": F(group.heldout),
           "noise": F(draw_starts(cfg, point.seed))}
    artifact = load_point_artifact(cfg, point, results_dir)
    if artifact is not None:
        out["generated"] = F(artifact["samples"].astype(float))
    return out


def output_path(cfg, point, out_dir="results/energies"):
    return (Path(out_dir) / cfg.name / cfg.compute_hash()[:12]
            / f"{point.key()}.npz")


def _number(text):
    return None if text.lower() == "none" else float(text)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("config")
    parser.add_argument("--beta", type=float, required=True)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--chi", type=_number, default=None,
                        help="chi_max, or none for the dense AM")
    parser.add_argument("--cutoff", type=_number, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--results", default="results/generation")
    parser.add_argument("--out", default="results/energies")
    args = parser.parse_args(argv)
    cfg = ExperimentConfig.from_yaml(args.config)
    chi = None if args.chi is None else int(args.chi)
    point = Point(args.beta, args.k, chi, args.cutoff, args.seed)
    path = output_path(cfg, point, args.out)
    e = point_energies(cfg, point, args.results)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **e)
    print(path, {g: float(np.nanmedian(v)) for g, v in e.items()})


if __name__ == "__main__":
    main()
