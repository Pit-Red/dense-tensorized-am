"""plan / work / merge / status / todo: a generation experiment on a cluster.

    python -m src.cluster plan   CONFIG        # login node, once
    python -m src.cluster work   CONFIG        # every Slurm task
    python -m src.cluster merge  CONFIG        # login node or a final job
    python -m src.cluster status CONFIG
    python -m src.cluster todo   CONFIG        # how many points are open

plan writes the points not yet in the store to the queue, most expensive
first; work runs a worker (src.cluster.worker); merge moves finished
records into the store and drops spent inits. Only plan and merge touch
SQLite. Every step is idempotent. The queue lives at
results/queue/<name>/<hash12>.
"""

import argparse
import os
import sys
from collections import Counter

from src.cluster.queue import STALE_AFTER, WorkQueue
from src.cluster.worker import cost, init_key, run_worker
from src.generative.config import ExperimentConfig
from src.generative.store import Store

DB = "generation.db"
RESULTS = os.path.join("results", "generation")


def default_queue(cfg, results=RESULTS):
    return os.path.join(os.path.dirname(os.path.normpath(results)) or ".",
                        "queue", cfg.name, cfg.compute_hash()[:12])


def plan(cfg, *, db=DB, queue=None, retry_failed=False):
    """Write the points not yet done in the store, largest first.

    Returns:
        How many points the plan holds.
    """
    queue = queue or default_queue(cfg)
    store = Store(db)
    try:
        done = store.done(store.experiment_id(cfg))
    finally:
        store.close()
    todo = sorted((p for p in cfg.points() if p not in done), key=cost,
                  reverse=True)
    q = WorkQueue(queue)
    if retry_failed:
        q.clear_failed()
    q.write_plan(todo)
    return len(todo)


def todo(cfg, *, db=DB, queue=None, retry_failed=False):
    """Count the grid points still to run, writing no plan.

    A point is done when the store or a queue record says so; failed
    records are open only with retry_failed.

    Returns:
        {"total": n, "done": d, "open": o}.
    """
    queue = queue or default_queue(cfg)
    store = Store(db)
    try:
        done = store.done(store.experiment_id(cfg))
    finally:
        store.close()
    failed = set()
    if os.path.isdir(os.path.join(queue, "records")):
        for r in WorkQueue(queue).records():
            (done if r["status"] == "done" else failed).add(r["point"])
    points = cfg.points()
    n_done = sum(1 for p in points if p in done)
    n_failed = 0 if retry_failed else \
        sum(1 for p in points if p in failed and p not in done)
    return {"total": len(points), "done": n_done,
            "open": len(points) - n_done - n_failed}


def merge(cfg, *, db=DB, queue=None):
    """Record every finished point in the store; drop finished inits.

    Returns:
        {"done": n, "failed": m} over the records merged.
    """
    q = WorkQueue(queue or default_queue(cfg))
    records = q.records()
    store = Store(db)
    try:
        experiment = store.experiment_id(cfg)
        for r in records:
            store.record(experiment, r["point"], r["status"], r["fields"],
                         r["artifact_path"], r["error"])
    finally:
        store.close()
    finished = {r["point"] for r in records}
    by_init = {}
    for p in q.read_plan():
        by_init.setdefault(init_key(p), []).append(p)
    for key, points in by_init.items():
        if all(p in finished for p in points):
            q.drop_init(key)
    counts = Counter(r["status"] for r in records)
    return {"done": counts["done"], "failed": counts["failed"]}


def status(cfg, *, queue=None):
    """Counts of planned, done, failed, running and open points."""
    q = WorkQueue(queue or default_queue(cfg))
    planned = q.read_plan()
    records = {r["point"]: r["status"] for r in q.records()}
    running = sum(1 for p in planned if p not in records
                  and q.is_claimed("point-" + p.key()))
    out = {"planned": len(planned),
           "done": sum(1 for s in records.values() if s == "done"),
           "failed": sum(1 for s in records.values() if s == "failed"),
           "running": running}
    out["open"] = out["planned"] - out["done"] - out["failed"] - running
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m src.cluster",
        description="Run a generation experiment on a cluster.")
    parser.add_argument("command", choices=("plan", "work", "merge",
                                            "status", "todo"))
    parser.add_argument("config")
    parser.add_argument("--db", default=DB)
    parser.add_argument("--results", default=RESULTS)
    parser.add_argument("--queue", default=None,
                        help="default: results/queue/<name>/<hash12>")
    parser.add_argument("--retry-failed", action="store_true",
                        help="plan: rerun points whose record is a failure")
    parser.add_argument("--stop-after", type=float, default=None,
                        help="work: seconds after which no point is started")
    parser.add_argument("--stale-after", type=float, default=STALE_AFTER,
                        help="work: seconds before a silent claim is retaken")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    cfg = ExperimentConfig.from_yaml(args.config)
    queue = args.queue or default_queue(cfg, args.results)

    if args.command == "plan":
        n = plan(cfg, db=args.db, queue=queue, retry_failed=args.retry_failed)
        print(f"{cfg.name}: {n} points planned in {queue}")
    elif args.command == "work":
        run_worker(cfg, queue=queue, results=args.results,
                   stop_after=args.stop_after, stale_after=args.stale_after,
                   verbose=not args.quiet)
    elif args.command == "merge":
        print(f"{cfg.name}: merged {merge(cfg, db=args.db, queue=queue)} "
              f"into {args.db}")
    elif args.command == "todo":
        counts = todo(cfg, db=args.db, queue=queue,
                      retry_failed=args.retry_failed)
        print(f"{cfg.name}: {counts['total']} points, {counts['done']} done,"
              f" {counts['open']} to run", file=sys.stderr)
        print(counts["open"])
    else:
        print(f"{cfg.name}: {status(cfg, queue=queue)}")
