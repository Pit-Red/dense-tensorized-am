"""Check that an MPS experiment and its dense reference are true twins.

At every (beta, K, seed) the energy MPS and the dense AM [Krotov &
Hopfield 2016] must store the same digits and descend from the same
noise, differing only by the truncation.

  check_energy: same data, states and pattern weights (the notebooks
      call this).
  check_twins: also the same descent, generation settings and chain
      order, and a dense point at every (beta, K, seed) of the MPS grid.

    python -m src.generative.twins MPS.yaml DENSE.yaml
"""

import argparse
import dataclasses
import sys

from src.generative.config import ExperimentConfig

# The model fields that define the energy; the rest of ModelConfig is either
# MPS construction (n_sweeps, batch_size, construction_seed) or dynamics.
ENERGY_MODEL_FIELDS = ("states", "weight_alpha")
# The model fields that define the paired dynamics.
ORDER_FIELDS = ("ordering", "ordering_seed")


def _differences(section, a, b, fields=None):
    a, b = dataclasses.asdict(a), dataclasses.asdict(b)
    names = fields if fields is not None else sorted(set(a) | set(b))
    return [f"{section}.{name}: {a.get(name)!r} vs {b.get(name)!r}"
            for name in names if a.get(name) != b.get(name)]


def _roles(mps, dense):
    if mps.model.type != "energy_mps":
        raise ValueError(f"{mps.name}: the first config must be energy_mps, "
                         f"got {mps.model.type}")
    if dense.model.type != "dense_am":
        raise ValueError(f"{dense.name}: the second config must be dense_am, "
                         f"got {dense.model.type}")


def _raise(mps, dense, problems):
    if problems:
        raise ValueError(
            f"{mps.name} and {dense.name} are not twins:\n  "
            + "\n  ".join(problems))


def energy_differences(mps, dense):
    """What makes the two energies differ, as readable lines."""
    return (_differences("data", mps.data, dense.data)
            + _differences("model", mps.model, dense.model,
                           ENERGY_MODEL_FIELDS))


def check_energy(mps, dense):
    """Raise ValueError unless the two configs define the same energy."""
    _raise(mps, dense, energy_differences(mps, dense))


def missing_points(mps, dense):
    """The (beta, K, seed) of the MPS grid that the dense grid lacks."""
    have = {(p.beta, p.n_patterns, p.seed) for p in dense.points()}
    want = sorted({(p.beta, p.n_patterns, p.seed) for p in mps.points()})
    return [key for key in want if key not in have]


def check_twins(mps, dense):
    """Raise ValueError unless dense is mps's paired reference, in full."""
    _roles(mps, dense)
    problems = energy_differences(mps, dense)
    problems += _differences("model", mps.model, dense.model, ORDER_FIELDS)
    problems += _differences("descent", mps.descent, dense.descent)
    problems += _differences("generation", mps.generation, dense.generation)
    problems += [f"no dense point at beta {b:g}, K {k}, seed {s}"
                 for b, k, s in missing_points(mps, dense)]
    _raise(mps, dense, problems)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("mps", help="the energy_mps config")
    parser.add_argument("dense", help="its dense_am reference")
    args = parser.parse_args(argv)
    mps = ExperimentConfig.from_yaml(args.mps)
    dense = ExperimentConfig.from_yaml(args.dense)
    try:
        check_twins(mps, dense)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1
    print(f"{args.mps} and {args.dense} are twins: "
          f"{len(mps.points())} MPS points, each with a dense pair")
    return 0


if __name__ == "__main__":
    sys.exit(main())
