"""One worker: pull points off the queue until none is left for it.

Any number of workers (array tasks, srun tasks, processes) share one
queue directory (src.cluster.queue). Each takes the most expensive free
point, runs it with src.generative.runner.run_point and writes its
record. The stage-1 init shared by a group's cutoffs is built once by
the first worker that needs it and cached in the queue; others take
other points meanwhile. A cached init is deleted once its last point is
done. stop_after stops a worker taking new points before its time limit;
an interrupted point is retaken after stale_after.
"""

import threading
import time
import traceback

from src.cluster.queue import STALE_AFTER, WorkQueue
from src.generative.data import draw_starts, load_group
from src.generative.runner import _failed, _log, format_duration, make_init
from src.generative.runner import run_point


def cost(point):
    """Relative cost, for ordering only: K x chi_max^2 (dense: K).

    The measured build time grows about linearly in K and quadratically in
    chi_max over the gen_full grid; only the ranking matters.
    """
    chi = point.chi_max or 1
    return point.n_patterns * chi * chi


def init_key(point):
    """The points sharing one init differ only in their cutoff."""
    return (f"beta{point.beta:g}_K{point.n_patterns}_chi{point.chi_max}"
            f"_seed{point.seed}")


class _Heartbeat:
    """Refresh this worker's claims every `every` seconds, in a thread."""

    def __init__(self, queue, every):
        self.queue, self.every = queue, every
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self.stop.wait(self.every):
            self.queue.heartbeat()

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()


class _GroupCache:
    """The data and noise of the last few (K, seed) groups this worker saw."""

    def __init__(self, cfg, size=2):
        self.cfg, self.size, self.store = cfg, size, {}

    def get(self, point):
        key = (point.n_patterns, point.seed)
        if key not in self.store:
            if len(self.store) >= self.size:
                self.store.pop(next(iter(self.store)))
            self.store[key] = (load_group(self.cfg, point.n_patterns,
                                          point.seed),
                               draw_starts(self.cfg, point.seed))
        return self.store[key]


def _ensure_init(cfg, q, groups, point, plan, verbose):
    """The cached init for `point`, building it if this worker may.

    Returns (init, seconds), or None when another worker is building it.
    A failed build is recorded as failed on every point that needed it.
    """
    key = init_key(point)
    if q.load_init(key) is None:
        if not q.try_claim("init-" + key):
            return None
        try:
            if q.load_init(key) is None:       # not built while we raced
                t0 = time.perf_counter()
                data, _ = groups.get(point)
                train = make_init(cfg, data, point)
                seconds = time.perf_counter() - t0
                q.save_init(key, train, seconds=seconds)
                if verbose:
                    _log(f"init {key} in {format_duration(seconds)} "
                         f"[{q.owner}]")
        except Exception:                               # noqa: BLE001
            error = traceback.format_exc()
            for other in plan:
                if init_key(other) == key and not q.is_finished(other):
                    q.write_record(_failed(other, error))
            return None
        finally:
            q.release("init-" + key)
    return q.load_init(key), q.init_seconds(key)


def _drop_finished_init(q, point, plan):
    """Delete point's init once every point sharing it is finished.

    Inits are the bulk of the queue (~200 MB at chi_max 128, D 784), so they
    go as soon as they are spent, not at the merge. Whichever worker
    finishes the last point drops it; a worker still loading it has its
    copy in memory already.
    """
    key = init_key(point)
    if all(q.is_finished(p) for p in plan if init_key(p) == key):
        q.drop_init(key)


def run_worker(cfg, *, queue, results, owner=None, stop_after=None,
               poll=30.0, stale_after=STALE_AFTER, heartbeat_every=60.0,
               verbose=False):
    """Work through the queue's plan.

    Args:
        cfg: the ExperimentConfig the plan was made for.
        queue: the queue directory.
        results: where artifacts go.
        owner: this worker's name in its claims (default host:pid:job).
        stop_after: seconds after which no new point is started.
        poll: seconds to wait when the only work left needs an init being
            built elsewhere.
        stale_after, heartbeat_every: see src.cluster.queue.
        verbose: log each init and point.

    Returns:
        {"done": n, "failed": n}, counted for this worker.
    """
    q = WorkQueue(queue, owner=owner, stale_after=stale_after)
    plan = q.read_plan()
    pending = [p for p in plan if not q.is_finished(p)]
    deadline = None if stop_after is None else time.time() + stop_after
    groups = _GroupCache(cfg)
    dense = cfg.model.type == "dense_am"
    counts = {"done": 0, "failed": 0}
    if verbose:
        _log(f"worker {q.owner}: {len(pending)} of {len(plan)} points open")

    with _Heartbeat(q, heartbeat_every):
        while pending:
            if deadline is not None and time.time() > deadline:
                if verbose:
                    _log(f"worker {q.owner}: time limit, stopping")
                break
            ran = waiting = False
            for point in list(pending):
                if q.is_finished(point):
                    pending.remove(point)
                    continue
                name = "point-" + point.key()
                if q.is_claimed(name):
                    continue
                init = init_s = None
                if not dense:
                    built = _ensure_init(cfg, q, groups, point, plan, verbose)
                    if built is None:
                        waiting = waiting or not q.is_finished(point)
                        continue
                    init, init_s = built
                if not q.try_claim(name):
                    continue
                try:
                    if q.is_finished(point):           # finished while we raced
                        record = None
                    else:
                        try:
                            data, starts = groups.get(point)
                        except Exception:              # noqa: BLE001
                            record = _failed(point, traceback.format_exc())
                        else:
                            record = run_point(cfg, point, data, starts,
                                               results, init=init,
                                               init_s=init_s, verbose=verbose)
                        q.write_record(record)
                        counts[record["status"]] += 1
                        if not dense:
                            _drop_finished_init(q, point, plan)
                finally:
                    q.release(name)
                pending.remove(point)
                ran = True
                break                   # back to the most expensive open point
            if ran:
                continue
            if waiting and pending:
                time.sleep(poll)
                continue
            break                       # the rest is held by live workers
    if verbose:
        _log(f"worker {q.owner}: finished, {counts}")
    return counts

