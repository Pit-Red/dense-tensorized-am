"""Disjoint-training-set test of generalisation [Kadkhodaie et al. 2024,
section 2].

Two models are built from disjoint halves A and B of a 2K class-balanced
MNIST train draw (data.subset) and descend from the same noise starts.
Models that memorise reach different fixed points from a start; models
that learned the same distribution reach the same one. The A half is the
gen_paper_mnist_large* sweep, the B half the *_disjoint configs.
"""

DISJOINT_PAIRS = {
    "snake column": ("configs/gen_paper_mnist_large.yaml",
                     "configs/gen_paper_mnist_large_disjoint.yaml"),
    "snake row": ("configs/gen_paper_mnist_large_snake.yaml",
                  "configs/gen_paper_mnist_large_snake_disjoint.yaml"),
    "snake column dense": (
        "configs/gen_paper_mnist_large_dense.yaml",
        "configs/gen_paper_mnist_large_dense_disjoint.yaml"),
    "snake row dense": (
        "configs/gen_paper_mnist_large_snake_dense.yaml",
        "configs/gen_paper_mnist_large_snake_dense_disjoint.yaml"),
}

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.generative.config import ExperimentConfig
from src.generative.results import load_artifact

ARRAYS = ("hamming_paired", "hamming_unpaired", "embed_paired",
          "embed_unpaired", "partner", "identical")


def derangement(n, rng):
    """A permutation of range(n) with no fixed point, redrawn until found
    (about e draws on average)."""
    if n < 2:
        raise ValueError(f"no derangement of {n} element(s)")
    while True:
        p = rng.permutation(n)
        if np.all(p != np.arange(n)):
            return p


def agreement(paired, unpaired):
    """1 - mean paired distance / mean unpaired distance: 0 when the shared
    start carries no information, 1 when both models reach the same state."""
    return float(1.0 - np.mean(paired) / np.mean(unpaired))


def compare(a, b, rng, embed=None):
    """Per-start distances between paired fixed points a[i], b[i] and the
    unpaired baseline a[i], b[partner[i]]. Hamming is the fraction of
    differing spins; embed, a function (n, D) -> (n, F), gives Euclidean
    feature distances (NaN without it)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"A samples {a.shape} and B samples {b.shape} "
                         "do not pair")
    partner = derangement(len(a), rng)
    out = {"hamming_paired": np.mean(a != b, axis=1),
           "hamming_unpaired": np.mean(a != b[partner], axis=1),
           "partner": partner, "identical": np.all(a == b, axis=1)}
    if embed is None:
        out["embed_paired"] = out["embed_unpaired"] = np.full(len(a), np.nan)
    else:
        ea, eb = embed(a), embed(b)
        out["embed_paired"] = np.linalg.norm(ea - eb, axis=1)
        out["embed_unpaired"] = np.linalg.norm(ea - eb[partner], axis=1)
    return out


def pair_point(cfg_a, cfg_b, point, out_dir="results/disjoint",
               results_dir="results/generation", label=None, embed=None):
    """Compare the A and B samples of `point` and write the result.

    Writes out_dir/<cfg_b.name>/<point.key()>.npz and returns its path, or
    None (with a note) when an artifact is missing or the pair is unusable.
    Reads local files only.
    """
    paths = [Path(c.artifact_path(point, results_dir)) for c in (cfg_a, cfg_b)]
    missing = [s for s, path in zip("AB", paths) if not path.is_file()]
    if missing:
        print(f"missing {'/'.join(missing)} artifact: {cfg_b.name} "
              f"{point.key()}")
        return None
    try:
        a, b = (load_artifact(str(path))["samples"] for path in paths)
        r = compare(a, b, np.random.default_rng(point.seed), embed=embed)
    except (ValueError, OSError, KeyError) as exc:
        print(f"skipped {cfg_b.name} {point.key()}: {exc}")
        return None
    path = Path(out_dir) / cfg_b.name / f"{point.key()}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    chi = np.nan if point.chi_max is None else point.chi_max
    np.savez(path, **r, label=label or cfg_b.name, config=cfg_b.name,
             dense=cfg_b.model.type == "dense_am", beta=point.beta,
             K=point.n_patterns, chi=chi, seed=point.seed)
    return path


def summarise(out_dir="results/disjoint"):
    """One row per pairing file under out_dir; rewrites summary.csv."""
    rows = []
    for path in sorted(Path(out_dir).glob("*/*.npz")):
        with np.load(path) as z:
            rows.append({
                "config": str(z["config"]), "ordering": str(z["label"]),
                "dense": bool(z["dense"]), "beta": float(z["beta"]),
                "K": int(z["K"]), "chi": float(z["chi"]),
                "seed": int(z["seed"]),
                "agreement_hamming": agreement(z["hamming_paired"],
                                               z["hamming_unpaired"]),
                "agreement_embed": agreement(z["embed_paired"],
                                             z["embed_unpaired"]),
                "identical_frac": float(z["identical"].mean()),
                "n": len(z["identical"])})
    table = pd.DataFrame(rows)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    table.to_csv(Path(out_dir) / "summary.csv", index=False)
    return table


def _embedder(cfg):
    from src.generative import features
    try:
        net = features.net_for(cfg)
    except FileNotFoundError as exc:
        print(f"no feature net ({exc}): Hamming only")
        return None
    return lambda states: features.embed(net, states)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--labels", nargs="*", default=list(DISJOINT_PAIRS))
    parser.add_argument("--no-embed", action="store_true")
    parser.add_argument("--results", default="results/generation")
    parser.add_argument("--out", default="results/disjoint")
    args = parser.parse_args(argv)
    for label in args.labels:
        a_path, b_path = DISJOINT_PAIRS[label]
        cfg_a = ExperimentConfig.from_yaml(a_path)
        paths = [b_path, b_path.replace(".yaml", "_chi800.yaml")]
        cfgs_b = [ExperimentConfig.from_yaml(p) for p in paths
                  if Path(p).is_file()]
        embed = None if args.no_embed else _embedder(cfgs_b[0])
        for cfg_b in cfgs_b:
            for point in cfg_b.points():
                pair_point(cfg_a, cfg_b, point, args.out, args.results,
                           label=label, embed=embed)
    table = summarise(args.out)
    print(f"{len(table)} pairs in {Path(args.out) / 'summary.csv'}")


if __name__ == "__main__":
    main()
