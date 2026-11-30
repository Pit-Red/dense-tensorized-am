"""MPS checkpoints: a point's trained train, saved beside its artifact.

    python -m src.generative.checkpoint CONFIG [--n-patterns 8000]
        [--chi-maxs 200] [--betas ...] [--cutoffs ...] [--seeds ...]
        [--task I --tasks N]

A checkpoint holds the cores of the energy MPS [Schollwöck 2011,
section 4] and the attributes its accessors read, so load() returns the
model the samples came from without rebuilding it. It lives at
hash12/mps/key.npz. The runner writes one per MPS point (or for
grid.checkpoint_seeds); backfill() writes missing ones. Patterns and
config-derived values are not stored; load() takes the patterns.

Format (FORMAT_VERSION 1), plain arrays: cores and core_shapes,
sv and sv_lengths, log_weights, meta_* and state_* (with none_names
and list_names).
"""

import argparse
import os
from pathlib import Path

import numpy as np

from src.energy.separation import Exponential
from src.energy.tensorized.circle_mps import CircleMPS
from src.energy.tensorized.energy_mps import EnergyMPS
from src.generative.config import ExperimentConfig
from src.generative.remote import fetch_artifact
from src.tn.core import TensorTrain
from src.tn.neuron_mps import neuron_permutation

FORMAT_VERSION = 1
CLASSES = {cls.__name__: cls for cls in (EnergyMPS, CircleMPS)}
# Rebuilt from the config or passed in, not stored.
DERIVED = ("patterns", "separation", "permutation", "site_of", "train",
           "singular_values", "log_weights")
# Checkpoints run to hundreds of MB at chi_max 200; artifacts to tens of KB.
DEFAULT_FETCH_MAX_MB = 1000.0


def path(cfg, point, results_dir="results/generation"):
    """results_dir/name/hash12/mps/key.npz: the artifact's folder, mps/."""
    artifact = Path(cfg.artifact_path(point, results_dir))
    return str(artifact.parent / "mps" / artifact.name)


def save(model, where, *, cfg, point):
    """Write `model` (an EnergyMPS or CircleMPS) to `where`, atomically."""
    name = type(model).__name__
    if name not in CLASSES:
        raise TypeError(f"only {sorted(CLASSES)} are checkpointed, got {name}")
    sites = model.train.sites
    svs = [np.asarray(s, dtype=float) for s in model.singular_values]
    arrays = {
        "cores": np.concatenate([a.ravel() for a in sites]),
        "core_shapes": np.array([a.shape for a in sites], dtype=np.int64),
        "sv": np.concatenate(svs) if svs else np.zeros(0),
        "sv_lengths": np.array([len(s) for s in svs], dtype=np.int64),
        "meta_class": np.array(name),
        "meta_hash": np.array(cfg.compute_hash()),
        "meta_key": np.array(point.key()),
        "meta_format": np.array(FORMAT_VERSION),
    }
    if model.log_weights is not None:
        arrays["log_weights"] = np.asarray(model.log_weights, dtype=float)
    none_names, list_names = [], []
    for attr, value in vars(model).items():
        if attr in DERIVED:
            continue
        if value is None:
            none_names.append(attr)
            continue
        if isinstance(value, list):
            list_names.append(attr)
        arrays[f"state_{attr}"] = np.asarray(value)
    arrays["none_names"] = np.array(none_names, dtype=str)
    arrays["list_names"] = np.array(list_names, dtype=str)
    where = Path(where)
    where.parent.mkdir(parents=True, exist_ok=True)
    part = where.with_name(where.name[:-len(".npz")] + ".part.npz")
    np.savez_compressed(part, **arrays)
    os.replace(part, where)


def _split(flat, lengths):
    out, start = [], 0
    for n in lengths:
        out.append(flat[start:start + n])
        start += n
    return out


def load(where, patterns, *, cfg, point):
    """The model saved at `where`, for this config's `point`.

    Raises:
        ValueError: if the file is another config's or another point's, or
            `patterns` is not the (K, D) set it was built from.
    """
    with np.load(where, allow_pickle=False) as z:
        if int(z["meta_format"]) != FORMAT_VERSION:
            raise ValueError(f"{where}: format {int(z['meta_format'])}, this "
                             f"code reads {FORMAT_VERSION}")
        if str(z["meta_hash"]) != cfg.compute_hash():
            raise ValueError(f"{where} was written under another config "
                             f"(hash {str(z['meta_hash'])[:12]}, not "
                             f"{cfg.compute_hash()[:12]})")
        if str(z["meta_key"]) != point.key():
            raise ValueError(f"{where} holds point {z['meta_key']}, not "
                             f"{point.key()}")
        cls = CLASSES[str(z["meta_class"])]
        none_names = set(z["none_names"].tolist())
        list_names = set(z["list_names"].tolist())
        state = {}
        for name in z.files:
            if not name.startswith("state_"):
                continue
            attr, value = name[len("state_"):], z[name]
            state[attr] = (value.tolist() if attr in list_names
                           else value.item() if value.ndim == 0 else value)
        state.update({attr: None for attr in none_names})
        shapes = [tuple(s) for s in z["core_shapes"]]
        sizes = [int(np.prod(s)) for s in shapes]
        sites = [a.reshape(s) for a, s in zip(_split(z["cores"], sizes),
                                              shapes)]
        svs = _split(z["sv"], z["sv_lengths"].tolist())
        log_weights = z["log_weights"] if "log_weights" in z.files else None

    patterns = np.asarray(patterns, dtype=float)
    if patterns.shape != (state["n_patterns"], state["n_neurons"]):
        raise ValueError(
            f"{where} was built from ({state['n_patterns']}, "
            f"{state['n_neurons']}) patterns, got {patterns.shape}")
    model = cls.__new__(cls)
    vars(model).update(state)
    model.patterns = patterns
    model.separation = Exponential(beta=model.beta)
    model.log_weights = log_weights
    model.permutation = neuron_permutation(model.n_neurons, model.ordering,
                                           seed=model.ordering_seed)
    model.site_of = np.argsort(model.permutation)
    model.train = TensorTrain(sites)
    model.singular_values = [np.array(s) for s in svs]
    return model


def available(where):
    """Whether the checkpoint is here or was just fetched from the cluster.

    Fetches up to DTAM_FETCH_CHECKPOINT_MAX_MB (default 1000); a larger one
    raises rather than silently rebuilding for a quarter of an hour.
    """
    max_mb = float(os.environ.get("DTAM_FETCH_CHECKPOINT_MAX_MB",
                                  DEFAULT_FETCH_MAX_MB))
    try:
        fetch_artifact(str(where), max_mb=max_mb)
    except FileNotFoundError:
        return False
    return True


# -- back-fill ---------------------------------------------------------------

def _selected(cfg, betas=None, n_patterns=None, chi_maxs=None, cutoffs=None,
              seeds=None):
    def keep(value, wanted):
        return wanted is None or any(
            (value is None and w is None)
            or (value is not None and w is not None
                and np.isclose(float(value), float(w)))
            for w in wanted)
    return [p for p in cfg.points()
            if keep(p.beta, betas) and keep(p.n_patterns, n_patterns)
            and keep(p.chi_max, chi_maxs) and keep(p.cutoff, cutoffs)
            and keep(p.seed, seeds)]


def backfill_groups(cfg, task=None, tasks=None, **select):
    """The (beta, K, seed, chi_max) groups to rebuild, this task's share.

    A group shares one stage-1 init across its cutoffs, so it is the unit
    of work; task i of N takes every N-th group, sorted largest K first so
    the long ones start early.
    """
    groups = sorted({(p.beta, p.n_patterns, p.seed, p.chi_max)
                     for p in _selected(cfg, **select)},
                    key=lambda g: (-g[1], -(g[3] or 0), g[0], g[2]))
    if tasks is None:
        return groups
    return groups[int(task)::int(tasks)]


def backfill(cfg, results_dir="results/generation", *, task=None, tasks=None,
             verbose=False, **select):
    """Write the missing checkpoints of the selected points.

    Each model is rebuilt as the runner built it and checked against the
    bond dimensions in its artifact; a mismatch is reported, not saved.

    Returns:
        {"written", "skipped", "mismatched"}: point keys.
    """
    import src.generative.runner as runner
    from src.generative.data import load_group

    report = {"written": [], "skipped": [], "mismatched": []}
    points = _selected(cfg, **select)
    for beta, k, seed, chi in backfill_groups(cfg, task, tasks, **select):
        group = [p for p in points
                 if (p.beta, p.n_patterns, p.seed, p.chi_max)
                 == (beta, k, seed, chi)]
        todo = [p for p in group if not Path(path(cfg, p, results_dir))
                .is_file()]
        report["skipped"].extend(p.key() for p in group if p not in todo)
        if not todo:
            continue
        data = load_group(cfg, k, seed)
        weights = runner.model_weights(cfg, data, todo[0])
        init = runner.make_init(cfg, data, todo[0])
        if verbose:
            runner._log(f"beta={beta:g} K={k} seed={seed}: init chi_max="
                        f"{chi} done, {len(todo)} cutoff(s) to compress")
        for p in todo:
            model, _ = runner.build_model(cfg, p, data, init, weights)
            artifact = cfg.artifact_path(p, results_dir)
            if Path(artifact).is_file():
                with np.load(artifact) as z:
                    recorded = z["bond_dims"].tolist()
                if recorded != list(model.bond_dims()):
                    report["mismatched"].append(p.key())
                    if verbose:
                        runner._log(f"{p.key()}: bond dims differ from the "
                                    "artifact's; not saved")
                    continue
            save(model, path(cfg, p, results_dir), cfg=cfg, point=p)
            report["written"].append(p.key())
            if verbose:
                runner._log(f"{p.key()}: checkpoint written")
    return report


SELECTION = (("betas", float), ("n-patterns", int), ("chi-maxs", int),
             ("cutoffs", float), ("seeds", int))


def _add_selection(parser):
    for name, kind in SELECTION:
        parser.add_argument(f"--{name}", type=kind, nargs="+")


def parse_selection(argv):
    """{betas, n_patterns, chi_maxs, cutoffs, seeds} from the CLI's grid
    options (None where not given); cluster/slurm/backfill.sh reads it."""
    parser = argparse.ArgumentParser()
    _add_selection(parser)
    return vars(parser.parse_args(argv))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Write the missing MPS checkpoints of a config's points.")
    parser.add_argument("config")
    parser.add_argument("--results-dir", default="results/generation")
    _add_selection(parser)
    parser.add_argument("--task", type=int)
    parser.add_argument("--tasks", type=int)
    args = vars(parser.parse_args(argv))
    task, tasks = args.pop("task"), args.pop("tasks")
    if (task is None) != (tasks is None):
        parser.error("--task and --tasks go together")
    cfg = ExperimentConfig.from_yaml(args.pop("config"))
    report = backfill(cfg, args.pop("results_dir"), task=task, tasks=tasks,
                      verbose=True, **args)
    print(f"{cfg.name}: {len(report['written'])} written, "
          f"{len(report['skipped'])} already there, "
          f"{len(report['mismatched'])} mismatched"
          + (f": {report['mismatched']}" if report["mismatched"] else ""),
          flush=True)
    return 1 if report["mismatched"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
