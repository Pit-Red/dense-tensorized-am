"""Shared logic of the generation notebooks.

The three notebooks (generalisation, clustering, gallery) each start from a
config and a database; this module loads that context once, looks up grid
points, and resolves the comparison a gallery point is shown against. Kept
here, tested, so the notebooks stay thin and cannot drift apart.
"""

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.generative.config import ExperimentConfig, Point
from src.generative.remote import available
from src.generative.twins import check_energy
from src.generative.results import load_artifact, load_points
from src.tn.neuron_mps import neuron_permutation


@dataclass
class Context:
    cfg: ExperimentConfig
    ref_cfg: Optional[ExperimentConfig]
    everything: pd.DataFrame     # every row of the experiment, any status
    df: pd.DataFrame             # its done points
    ref: Optional[pd.DataFrame]  # the reference's done points, or None
    side: int                    # image side, sqrt(D)
    permutation: np.ndarray      # chain site -> neuron


def load_context(config, reference=None, db="generation.db",
                 require_db=True):
    """The experiment's rows (matched by config hash) and its reference's.

    Paths are relative to the repository root.

    Args:
        require_db: False returns empty frames for a missing database.

    Raises:
        FileNotFoundError: for a missing config, reference or database.
    """
    for name, value in (("CONFIG", config), ("REFERENCE", reference)):
        if value and not Path(value).is_file():
            raise FileNotFoundError(f"{name} = {value!r} not found under "
                                    f"{Path.cwd()}")
    if not Path(db).is_file() and require_db:
        raise FileNotFoundError(
            f"no database at {Path.cwd() / db}. Run the experiment first, "
            f"from {Path.cwd()}:\n    python -m src.generative.runner "
            f"{config}")
    cfg = ExperimentConfig.from_yaml(config)
    ref_cfg = ExperimentConfig.from_yaml(reference) if reference else None
    if ref_cfg is not None:
        # A comparison against a reference with another energy is not a
        # comparison of compression; refuse it rather than warn.
        check_energy(cfg, ref_cfg)

    if Path(db).is_file():
        rows = load_points(db, status=None)
    else:
        rows = pd.DataFrame(columns=["name", "hash", "beta", "n_patterns",
                                     "chi_max", "cutoff", "seed", "status",
                                     "artifact_path", "gen_knn_dist_mean",
                                     "gen_knn_dist_patterns"])
    rows = rows.assign(cutoff=rows["cutoff"].astype(float))
    everything = rows[rows["hash"] == cfg.compute_hash()]
    df = _derive(everything[everything["status"] == "done"].copy())
    ref = None
    if ref_cfg is not None:
        ref = _derive(rows[(rows["hash"] == ref_cfg.compute_hash())
                           & (rows["status"] == "done")].copy())
        if not len(ref):
            ref = None
    permutation = neuron_permutation(cfg.data.n_neurons, cfg.model.ordering,
                                     seed=cfg.model.ordering_seed)
    return Context(cfg, ref_cfg, everything, df, ref,
                   int(round(cfg.data.n_neurons ** 0.5)), permutation)


def _derive(frame):
    """Derived columns: kNN distance relative to real digits' own."""
    frame["gen_knn_vs_real"] = (frame["gen_knn_dist_mean"]
                                / frame["gen_knn_dist_patterns"])
    return frame


def summary(ctx):
    """One line: how much of the grid (and of the reference) is done.

    load_context has already refused a reference with another energy."""
    line = (f"{ctx.cfg.name}: {len(ctx.df)} done of {len(ctx.cfg.points())} "
            "grid points")
    if ctx.ref_cfg is not None:
        line += (f"; reference {ctx.ref_cfg.name}: "
                 f"{0 if ctx.ref is None else len(ctx.ref)} done")
    return line


@dataclass
class Sweep:
    """Experiments that differ only in model.weight_alpha, side by side."""
    contexts: list               # one Context per alpha, in the given order
    df: pd.DataFrame             # done MPS points of every alpha, + "alpha"
    ref: pd.DataFrame            # done dense points of every alpha, + "alpha"

    @property
    def alphas(self):
        return [ctx.cfg.model.weight_alpha for ctx in self.contexts]

    def summary(self):
        """One line per alpha: done points of the MPS and of its dense twin."""
        lines = []
        for ctx in self.contexts:
            alpha = ctx.cfg.model.weight_alpha
            line = (f"alpha {alpha:g}: {ctx.cfg.name} "
                    f"{int((self.df['alpha'] == alpha).sum())} done of "
                    f"{len(ctx.cfg.points())}")
            if ctx.ref_cfg is not None:
                line += (f"; dense {ctx.ref_cfg.name} "
                         f"{int((self.ref['alpha'] == alpha).sum())} done of "
                         f"{len(ctx.ref_cfg.points())}")
            lines.append(line)
        return "\n".join(lines)


def _on_grid(frame, cfg):
    """The rows whose point is in cfg's grid. The hash ignores the grid, so
    an experiment can also hold rows of an older, wider grid."""
    if not len(frame):
        return frame
    keys = {(p.beta, p.n_patterns, p.chi_max, p.cutoff, p.seed)
            for p in cfg.points()}
    keep = [(float(r.beta), int(r.n_patterns),
             None if pd.isna(r.chi_max) else int(r.chi_max),
             None if pd.isna(r.cutoff) else float(r.cutoff), int(r.seed))
            in keys for r in frame.itertuples()]
    return frame[np.array(keep, dtype=bool)]


def load_sweep(configs, references=None, db="generation.db"):
    """The experiments of an alpha sweep and their dense twins, one frame each.

    Each frame has an "alpha" column and only its config's grid.

    Args:
        configs: MPS config paths, one per alpha.
        references: dense twin paths, parallel to configs (None skips).

    Raises:
        ValueError: if a twin's weight_alpha differs from its config's.
    """
    references = references or [None] * len(configs)
    contexts, mps, dense = [], [], []
    for config, reference in zip(configs, references):
        ctx = load_context(config, reference, db)
        alpha = ctx.cfg.model.weight_alpha
        if ctx.ref_cfg is not None and ctx.ref_cfg.model.weight_alpha != alpha:
            raise ValueError(
                f"{reference} has model.weight_alpha "
                f"{ctx.ref_cfg.model.weight_alpha:g} but {config} has "
                f"{alpha:g}: a dense twin must weigh its patterns the same")
        contexts.append(ctx)
        mps.append(_on_grid(ctx.df, ctx.cfg).assign(alpha=alpha))
        if ctx.ref is not None:
            dense.append(_on_grid(ctx.ref, ctx.ref_cfg).assign(alpha=alpha))
    columns = mps[0].columns if mps else []
    return Sweep(contexts, pd.concat(mps, ignore_index=True),
                 pd.concat(dense, ignore_index=True) if dense
                 else pd.DataFrame(columns=columns))


def sweep_samples(sweep, *, beta, k, chi_max, cutoff, seed,
                  results_dir="results/generation"):
    """{label: (n_samples, D) states}: the noise, then every alpha's samples
    at one grid point (and its dense twin's, where written), start by start.

    Every model at a seed descends from the same draw_starts noise, so row
    i of each column began from the same start. A model whose artifact is
    not written (or not fetchable) is left out.
    """
    from src.generative.data import draw_starts
    columns = {"noise": draw_starts(sweep.contexts[0].cfg, seed)}
    for ctx in sweep.contexts:
        label = f"alpha {ctx.cfg.model.weight_alpha:g}"
        for cfg, point, name in (
                (ctx.cfg, Point(beta, k, chi_max, cutoff, seed), label),
                (ctx.ref_cfg, Point(beta, k, None, None, seed),
                 f"dense, {label}")):
            if cfg is None:
                continue
            artifact = load_point_artifact(cfg, point, results_dir)
            if artifact is not None:
                columns[name] = np.asarray(artifact["samples"], dtype=float)
    return columns


def pick(frame, **want):
    """The first done row matching the selection.

    None means any; for cutoff, "none" selects the fixed-width point.

    Raises:
        ValueError: when nothing matches, listing what is recorded.
    """
    rows = frame
    for key, value in want.items():
        if value is None:
            continue
        if key == "cutoff":
            rows = (rows[rows["cutoff"].isna()] if value == "none" else
                    rows[np.isclose(rows["cutoff"].fillna(-1.0), value)])
        else:
            rows = rows[np.isclose(rows[key].astype(float), float(value))]
    if not len(rows):
        recorded = (frame.groupby(["beta", "n_patterns"])["seed"]
                    .apply(lambda s: sorted(set(s))).to_dict())
        listing = "; ".join(f"beta={b:g} K={k} seeds {s}"
                            for (b, k), s in recorded.items()) or "nothing"
        raise ValueError(
            f"no done point matches {want}. Recorded so far: {listing}. "
            "(A group's points are recorded once the whole group finishes.)")
    return rows.iloc[0]


def describe(row, versus=None):
    """'chi_max 32, cutoff 0.001' or 'chi_max 32, fixed width'.

    versus: the row this one is shown next to; beta, K and seed are named
    first wherever the two differ (they are shared otherwise, and would
    only crowd the label).
    """
    width = ("fixed width" if pd.isna(row["cutoff"])
             else f"cutoff {row['cutoff']:g}")
    parts = []
    if versus is not None:
        for key, name in (("beta", "beta"), ("n_patterns", "K"),
                          ("seed", "seed")):
            if not np.isclose(float(row[key]), float(versus[key])):
                value = row[key]
                parts.append(f"{name} {value:g}" if key == "beta"
                             else f"{name} {int(value)}")
    return ", ".join(parts + [f"chi_max {int(row['chi_max'])}", width])


def as_point(row):
    """The grid Point of a row or point Series."""
    chi, cut = row["chi_max"], row["cutoff"]
    return Point(float(row["beta"]), int(row["n_patterns"]),
                 None if pd.isna(chi) else int(chi),
                 None if pd.isna(cut) else float(cut), int(row["seed"]))


def _row_for(frame, point, path):
    """The recorded row of `point` (with metrics) if any, else its axes only;
    either way pointing at `path`."""
    if frame is not None and len(frame):
        same = frame[np.isclose(frame["beta"].astype(float), point.beta)
                     & (frame["n_patterns"] == point.n_patterns)
                     & (frame["seed"] == point.seed)
                     & (frame["chi_max"].isna() if point.chi_max is None
                        else frame["chi_max"] == point.chi_max)
                     & (frame["cutoff"].isna() if point.cutoff is None
                        else np.isclose(frame["cutoff"].fillna(-1.0),
                                        point.cutoff))]
        if len(same):
            row = same.iloc[0].copy()
            row["artifact_path"] = path
            return row
    return pd.Series({"beta": point.beta, "n_patterns": point.n_patterns,
                      "chi_max": (np.nan if point.chi_max is None
                                  else point.chi_max),
                      "cutoff": np.nan if point.cutoff is None else point.cutoff,
                      "seed": point.seed, "artifact_path": path})


def point_from_npz(ctx, path):
    """(row, matches_config) for a point given by its artifact file.

    The point's identity comes from the file name, so no database row is
    needed; its metrics are attached when the row exists. matches_config is
    False when the file sits under another config's hash folder -- its
    stored digits and chain order would then not be this config's.
    """
    point = Point.from_key(Path(path).stem)
    matches = Path(path).parent.name == ctx.cfg.compute_hash()[:12]
    return _row_for(ctx.df, point, str(path)), matches


def resolve_comparison(ctx, point, spec, results_dir=None):
    """(label, row, config) of what `point` is compared against.

    spec is "dense" (the dense AM at the same beta, K, seed) or a dict
    selecting another grid point, inheriting unspecified fields from
    `point`. With results_dir the partner is found by its artifact file.

    Raises:
        ValueError: if the reference is missing or has no such point.
    """
    if results_dir is not None:
        return _resolve_by_file(ctx, point, spec, results_dir)
    if spec == "dense":
        if ctx.ref is None:
            raise ValueError("COMPARE_WITH = 'dense' needs reference results")
        rows = ctx.ref[np.isclose(ctx.ref["beta"], point["beta"])
                       & (ctx.ref["n_patterns"] == point["n_patterns"])
                       & (ctx.ref["seed"] == point["seed"])]
        if not len(rows):
            raise ValueError(
                f"the reference has no done point at beta={point['beta']:g}, "
                f"K={point['n_patterns']}, seed={point['seed']}")
        return "dense AM", rows.iloc[0], ctx.ref_cfg
    want = {k: point[k] for k in ("beta", "n_patterns", "chi_max", "seed")}
    want["cutoff"] = "none" if pd.isna(point["cutoff"]) else point["cutoff"]
    want.update(spec)
    row = pick(ctx.df, **want)
    return describe(row, versus=point), row, ctx.cfg


def _resolve_by_file(ctx, point, spec, results_dir):
    base = as_point(point)
    if spec == "dense":
        if ctx.ref_cfg is None:
            raise ValueError("COMPARE_WITH = 'dense' needs a REFERENCE config")
        other = Point(base.beta, base.n_patterns, None, None, base.seed)
        cfg, frame, label = ctx.ref_cfg, ctx.ref, "dense AM"
    else:
        fields = base._asdict()
        for key, value in spec.items():
            fields[key] = None if value == "none" else value
        other = Point(**fields)
        cfg, frame, label = ctx.cfg, ctx.df, None
    path = cfg.artifact_path(other, results_dir)
    if not available(path):
        raise ValueError(f"no artifact for {other.key()} yet: {path}")
    row = _row_for(frame, other, path)
    return (label or describe(row, versus=point)), row, cfg


def load_point_artifact(cfg, point, results_dir="results/generation"):
    """The .npz artifact of `point` under `cfg`, or None if not written yet.

    Found by file, so no database row is needed; a file only on the cluster
    is fetched (src.generative.remote).
    """
    path = Path(cfg.artifact_path(point, results_dir))
    return load_artifact(path) if available(path) else None


def rebuild_model(cfg, point, data, cache_dir=None,
                  results_dir="results/generation"):
    """(model, order): the model of `point`, as the runner built it.

    An energy MPS is read from its checkpoint (src.generative.checkpoint),
    fetched from the cluster if needed; otherwise it is rebuilt with the
    runner's seeds and its checkpoint written. A pickle under
    cache_dir/name/hash12/key.pkl is also accepted. The dense AM is rebuilt
    and never saved.
    """
    from src.generative import checkpoint
    from src.generative.runner import build_model, make_init, model_weights
    if cfg.model.type == "dense_am":
        return build_model(cfg, point, data, None,
                           model_weights(cfg, data, point))
    saved = checkpoint.path(cfg, point, results_dir)
    if checkpoint.available(saved):
        if data is None:
            from src.generative.data import load_group
            data = load_group(cfg, point.n_patterns, point.seed)
        return checkpoint.load(saved, data.patterns, cfg=cfg,
                               point=point), None
    path = None
    if cache_dir is not None:
        path = (Path(cache_dir) / cfg.name / cfg.compute_hash()[:12]
                / f"{point.key()}.pkl")
        if path.is_file():
            with open(path, "rb") as handle:
                return pickle.load(handle), None
    model, _ = build_model(cfg, point, data, make_init(cfg, data, point),
                           model_weights(cfg, data, point))
    checkpoint.save(model, saved, cfg=cfg, point=point)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as handle:
            pickle.dump(model, handle)
    return model, None
