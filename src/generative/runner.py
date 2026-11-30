"""Run a generation experiment over its grid.

    python -m src.generative.runner configs/gen_paper_mnist.yaml [--workers N]

The unit of work is a group (beta, K, seed), whose data and noise are
drawn once; for an energy MPS one stage-1 init per chi_max is shared by
the group's cutoffs. Groups run in a process pool; only the parent writes
the store. Done points are skipped and failures recorded without stopping
the sweep. --quiet turns off progress output.
"""

import argparse
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context

import numpy as np

from src.energy.circle_am import CircleAM
from src.energy.dense_am import DenseAM
from src.energy.pattern_weights import pattern_weights
from src.energy.separation import Exponential
from src.generative import checkpoint
from src.generative.config import ExperimentConfig, Point
from src.generative.data import draw_starts, load_group
from src.generative.evaluate import evaluate, model_fields
from src.generative.model import build_init, compress
from src.generative.store import Store
from src.tn.neuron_mps import neuron_permutation

THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                    "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def format_duration(seconds):
    """35s, 4m12s, 1h02m."""
    seconds = int(round(seconds))
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m{seconds % 60:02d}s"
    return f"{seconds // 3600}h{(seconds % 3600) // 60:02d}m"


def _log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def _failed(point, error):
    return {"point": point, "status": "failed", "fields": {},
            "artifact_path": None, "error": error}


def _finish(cfg, point, model, data, starts, results_dir, order, timings,
            weights=None):
    """Evaluate a built model and write its artifact (with its pattern
    weights, when it has them) and, for an MPS, its checkpoint."""
    fields, artifact = evaluate(model, data, starts, beta=point.beta, cfg=cfg,
                                order=order)
    size, size_artifact = model_fields(model)
    fields.update(size)
    fields.update(timings)
    artifact.update(size_artifact)
    if weights is not None:
        artifact["w"], artifact["log_rho"] = weights
    path = cfg.artifact_path(point, results_dir)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **artifact)
    if cfg.model.type != "dense_am" and cfg.saves_checkpoint(point):
        # The train itself, so notebooks read the model instead of building
        # it again (the DenseAM is its patterns: nothing to save).
        checkpoint.save(model, checkpoint.path(cfg, point, results_dir),
                        cfg=cfg, point=point)
    return {"point": point, "status": "done", "fields": fields,
            "artifact_path": path, "error": None}


def run_group(cfg_dict, group, cells, results_dir, verbose=False):
    """Build, descend and evaluate every cell of one (beta, K, seed) group.

    Takes the config as a plain dict so it pickles across a spawn pool.
    Returns one record per cell, done or failed.
    """
    out = _run_group(cfg_dict, group, cells, results_dir, verbose)
    if verbose:
        for r in out:
            if r["status"] == "failed":
                reason = r["error"].strip().splitlines()[-1]
                _log(f"{r['point'].key()} FAILED [pid {os.getpid()}]: "
                     f"{reason}")
    return out


def _report(verbose, record, started):
    """Log a finished point with its wall time, then return the record."""
    if verbose and record["status"] == "done":
        _log(f"{record['point'].key()} done in "
             f"{format_duration(time.perf_counter() - started)} "
             f"[pid {os.getpid()}]")
    return record


def dense_order(cfg):
    """The dense reference's visit order: the chain order of its MPS twin."""
    return neuron_permutation(cfg.data.n_neurons, cfg.model.ordering,
                              seed=cfg.model.ordering_seed)


def model_weights(cfg, data, point):
    """(w, log_rho) of the stored patterns at this beta, or None when
    model.weight_alpha is 0 -- the unweighted model, untouched."""
    if not cfg.model.weight_alpha:
        return None
    return pattern_weights(data.patterns, point.beta, cfg.model.weight_alpha)


def _log_weights(weights):
    return None if weights is None else np.log(weights[0])


def make_init(cfg, data, point):
    """The stage-1 init every cutoff at (beta, K, seed, chi_max) shares."""
    m = cfg.model
    return build_init(data.patterns, point.beta, point.chi_max,
                      ordering=m.ordering, ordering_seed=m.ordering_seed,
                      construction_seed=m.construction_seed,
                      batch_size=m.batch_size,
                      log_weights=_log_weights(model_weights(cfg, data,
                                                             point)))


def build_model(cfg, point, data, init, weights=None):
    """(model, order): the model of `point`, as every caller must build it.

    The one place a point's model is made -- run_point and the notebooks'
    rebuild_model both come here, so a rebuilt model is the one the samples
    came from. An energy MPS starts from `init` (make_init); the dense
    reference ignores it. weights is model_weights(cfg, data, point).
    """
    if cfg.model.type == "dense_am":
        model = (CircleAM(data.patterns, point.beta)
                 if cfg.model.states == "circle"
                 else DenseAM(data.patterns, Exponential(beta=point.beta),
                              log_weights=_log_weights(weights)))
        return model, dense_order(cfg)
    m = cfg.model
    model = compress(data.patterns, point.beta, init,
                     chi_max=point.chi_max, cutoff=point.cutoff,
                     ordering=m.ordering, ordering_seed=m.ordering_seed,
                     n_sweeps=m.n_sweeps, states=m.states,
                     log_weights=_log_weights(weights))
    return model, None


def run_point(cfg, point, data, starts, results_dir, *, init=None,
              init_s=None, verbose=False):
    """Build, descend and evaluate one point; return its record.

    The one place a point is computed, shared by the local runner and the
    cluster worker (src.cluster.worker), so the two give the same rows.
    An energy MPS starts from `init` (make_init); the dense reference needs
    none. A failure becomes a failed record.
    """
    try:
        t0 = time.perf_counter()
        weights = model_weights(cfg, data, point)
        model, order = build_model(cfg, point, data, init, weights)
        timings = {"build_s": time.perf_counter() - t0}
        if cfg.model.type != "dense_am":
            timings = {"init_s": init_s, **timings}
        return _report(verbose, _finish(cfg, point, model, data, starts,
                                        results_dir, order, timings,
                                        weights), t0)
    except Exception:                                   # noqa: BLE001
        return _failed(point, traceback.format_exc())


def _run_group(cfg_dict, group, cells, results_dir, verbose):
    cfg = ExperimentConfig.from_dict(cfg_dict)
    beta, n_patterns, seed = group
    points = [Point(beta, n_patterns, chi, cut, seed) for chi, cut in cells]
    try:
        data = load_group(cfg, n_patterns, seed)
        starts = draw_starts(cfg, seed)
    except Exception:                                   # noqa: BLE001
        return [_failed(p, traceback.format_exc()) for p in points]

    if cfg.model.type == "dense_am":
        return [run_point(cfg, p, data, starts, results_dir, verbose=verbose)
                for p in points]

    out = []
    by_width = {}
    for p in points:
        by_width.setdefault(p.chi_max, []).append(p)
    for chi_max, width_points in by_width.items():
        try:
            t0 = time.perf_counter()
            init = make_init(cfg, data, width_points[0])
            init_s = time.perf_counter() - t0
            if verbose:
                _log(f"beta={beta:g} K={n_patterns} seed={seed}: init "
                     f"chi_max={chi_max} in {format_duration(init_s)} "
                     f"[pid {os.getpid()}]")
        except Exception:                               # noqa: BLE001
            out.extend(_failed(p, traceback.format_exc())
                       for p in width_points)
            continue
        out.extend(run_point(cfg, p, data, starts, results_dir, init=init,
                             init_s=init_s, verbose=verbose)
                   for p in width_points)
    return out


def run(cfg, db_path="generation.db", results_dir="results/generation",
        workers=1, verbose=False):
    """Run every point not yet done; return {"done", "failed", "skipped"}.

    verbose prints progress (see the module docstring); off by default so
    library and test callers stay quiet.
    """
    store = Store(db_path)
    try:
        experiment = store.experiment_id(cfg)
        done = store.done(experiment)
        todo, skipped = [], 0
        for group, cells in cfg.groups().items():
            remaining = [c for c in cells
                         if Point(group[0], group[1], c[0], c[1], group[2])
                         not in done]
            skipped += len(cells) - len(remaining)
            if remaining:
                todo.append((group, remaining))
        counts = {"done": 0, "failed": 0, "skipped": skipped}
        total = sum(len(cells) for _, cells in todo)
        started = time.perf_counter()
        finished_groups = [0]
        if verbose:
            _log(f"{cfg.name}: {total} points to run in {len(todo)} groups "
                 f"({skipped} already done), {max(workers, 1)} worker(s)")

        def save(records):
            for r in records:
                store.record(experiment, r["point"], r["status"], r["fields"],
                             r["artifact_path"], r["error"])
                counts[r["status"]] += 1
            finished_groups[0] += 1
            if verbose:
                finished = counts["done"] + counts["failed"]
                elapsed = time.perf_counter() - started
                eta = elapsed / finished * (total - finished)
                _log(f"group {finished_groups[0]}/{len(todo)} finished | "
                     f"{counts['done']} done, {counts['failed']} failed of "
                     f"{total} | elapsed {format_duration(elapsed)} | "
                     f"ETA {format_duration(eta)}")

        def summary():
            if verbose:
                _log(f"finished in "
                     f"{format_duration(time.perf_counter() - started)}: "
                     f"{counts}")
            return counts

        cfg_dict = cfg.to_dict()
        if workers <= 1:
            for group, cells in todo:
                save(run_group(cfg_dict, group, cells, results_dir, verbose))
            return summary()

        saved = {v: os.environ.get(v) for v in THREAD_VARIABLES}
        os.environ.update({v: "1" for v in THREAD_VARIABLES})
        try:
            with ProcessPoolExecutor(max_workers=workers,
                                     mp_context=get_context("spawn")) as pool:
                futures = [pool.submit(run_group, cfg_dict, group, cells,
                                       results_dir, verbose)
                           for group, cells in todo]
                for future in as_completed(futures):
                    save(future.result())
        finally:
            for v, value in saved.items():
                if value is None:
                    os.environ.pop(v, None)
                else:
                    os.environ[v] = value
        return summary()
    finally:
        store.close()


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Run a generation experiment over its grid.")
    parser.add_argument("config")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--db", default="generation.db")
    parser.add_argument("--results", default="results/generation")
    parser.add_argument("--quiet", action="store_true",
                        help="no progress lines, only the final summary")
    args = parser.parse_args(argv)
    summary = run(ExperimentConfig.from_yaml(args.config), db_path=args.db,
                  results_dir=args.results, workers=args.workers,
                  verbose=not args.quiet)
    if args.quiet:
        print(summary)


if __name__ == "__main__":
    main()
