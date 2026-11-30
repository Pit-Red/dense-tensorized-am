"""plan / work / merge: the cluster path gives the local runner's rows."""

import sqlite3
from multiprocessing import get_context

from src.cluster import cli
from src.cluster.queue import WorkQueue
from src.cluster.worker import cost, run_worker
from src.generative.config import ExperimentConfig, Point
from src.generative.runner import run
from tests.generative.test_config import body
from tests.generative.test_runner import rows


def cfg_of(**overrides):
    return ExperimentConfig.from_dict(body(**overrides))


def paths(tmp_path, name):
    return {"db": str(tmp_path / f"{name}.db"),
            "results": str(tmp_path / f"{name}_res"),
            "queue": str(tmp_path / f"{name}_queue")}


def cluster_run(cfg, p, n_workers=1):
    cli.plan(cfg, db=p["db"], queue=p["queue"])
    for i in range(n_workers):
        run_worker(cfg, queue=p["queue"], results=p["results"],
                   owner=f"w{i}")
    return cli.merge(cfg, db=p["db"], queue=p["queue"])


def test_the_cluster_path_gives_the_runner_rows(tmp_path):
    cfg = cfg_of(**{"grid.seeds": [0, 1, 2]})
    local, cluster = paths(tmp_path, "local"), paths(tmp_path, "cluster")
    run(cfg, db_path=local["db"], results_dir=local["results"])
    assert cluster_run(cfg, cluster) == {"done": 6, "failed": 0}
    assert rows(cluster["db"]) == rows(local["db"])


def test_the_dense_reference_runs_on_the_cluster_path(tmp_path):
    d = body(**{"model.type": "dense_am"})
    d["grid"]["chi_maxs"], d["grid"]["cutoffs"] = [None], [None]
    cfg = ExperimentConfig.from_dict(d)
    local, cluster = paths(tmp_path, "local"), paths(tmp_path, "cluster")
    run(cfg, db_path=local["db"], results_dir=local["results"])
    cluster_run(cfg, cluster)
    assert rows(cluster["db"]) == rows(local["db"])


def test_an_init_is_built_once_and_shared(tmp_path, monkeypatch):
    import src.cluster.worker as worker
    built = []
    original = worker.make_init

    def counting(cfg, data, point):
        built.append(point.chi_max)
        return original(cfg, data, point)

    monkeypatch.setattr(worker, "make_init", counting)
    cfg = cfg_of(**{"grid.seeds": [0]})      # 1 init, 2 cutoffs share it
    p = paths(tmp_path, "c")
    cluster_run(cfg, p, n_workers=2)
    assert built == [4]


def test_the_plan_skips_points_already_in_the_database(tmp_path):
    cfg = cfg_of()
    p = paths(tmp_path, "c")
    run(cfg, db_path=p["db"], results_dir=p["results"])
    wider = cfg_of(**{"grid.seeds": [0, 1, 2]})
    assert cli.plan(wider, db=p["db"], queue=p["queue"]) == 2


def test_todo_counts_the_open_points_without_writing_a_plan(tmp_path):
    cfg = cfg_of()
    p = paths(tmp_path, "c")
    run(cfg, db_path=p["db"], results_dir=p["results"])
    wider = cfg_of(**{"grid.seeds": [0, 1, 2]})
    assert cli.todo(wider, db=p["db"], queue=p["queue"]) == \
        {"total": 6, "done": 4, "open": 2}
    assert not (tmp_path / "c_queue").exists()


def test_todo_counts_unmerged_records_as_finished(tmp_path):
    p = paths(tmp_path, "c")
    cfg = cfg_of()
    cli.plan(cfg, db=p["db"], queue=p["queue"])
    q = WorkQueue(p["queue"])
    done, failed = q.read_plan()[:2]
    for point, status in ((done, "done"), (failed, "failed")):
        q.write_record({"point": point, "status": status, "fields": {},
                        "artifact_path": None, "error": None})
    assert cli.todo(cfg, db=p["db"], queue=p["queue"]) == \
        {"total": 4, "done": 1, "open": 2}
    assert cli.todo(cfg, db=p["db"], queue=p["queue"],
                    retry_failed=True) == {"total": 4, "done": 1, "open": 3}


def test_the_most_expensive_points_go_first(tmp_path):
    small = Point(0.5, 6, 4, None, 0)
    assert cost(Point(0.5, 60, 4, None, 0)) > cost(small)
    assert cost(Point(0.5, 6, 16, None, 0)) > cost(small)
    cfg = cfg_of(**{"grid.n_patterns": [6, 9], "grid.chi_maxs": [2, 4]})
    p = paths(tmp_path, "c")
    cli.plan(cfg, db=p["db"], queue=p["queue"])
    plan = WorkQueue(p["queue"]).read_plan()
    assert [cost(x) for x in plan] == sorted(map(cost, plan), reverse=True)


def test_a_failure_is_merged_and_the_rest_continue(tmp_path, monkeypatch):
    import src.cluster.worker as worker
    original = worker.load_group

    def flaky(cfg, n_patterns, seed):
        if seed == 1:
            raise RuntimeError("no data for seed 1")
        return original(cfg, n_patterns, seed)

    monkeypatch.setattr(worker, "load_group", flaky)
    p = paths(tmp_path, "c")
    assert cluster_run(cfg_of(), p) == {"done": 2, "failed": 2}
    errors = sqlite3.connect(p["db"]).execute(
        "SELECT error FROM points WHERE status = 'failed'").fetchall()
    assert all("no data for seed 1" in e[0] for e in errors)


def test_retry_failed_reruns_only_the_failures(tmp_path):
    p = paths(tmp_path, "c")
    cfg = cfg_of()
    cli.plan(cfg, db=p["db"], queue=p["queue"])
    q = WorkQueue(p["queue"])
    plan = q.read_plan()
    q.write_record({"point": plan[0], "status": "failed", "fields": {},
                    "artifact_path": None, "error": "killed"})
    assert cli.plan(cfg, db=p["db"], queue=p["queue"],
                    retry_failed=True) == 4
    run_worker(cfg, queue=p["queue"], results=p["results"], owner="w")
    assert cli.merge(cfg, db=p["db"], queue=p["queue"]) == \
        {"done": 4, "failed": 0}


def _work(args):
    cfg_dict, queue, results, owner = args
    run_worker(ExperimentConfig.from_dict(cfg_dict), queue=queue,
               results=results, owner=owner)


def test_concurrent_workers_run_every_point_exactly_once(tmp_path):
    """Four processes on one queue, as four Slurm tasks would be."""
    cfg = cfg_of(**{"grid.seeds": [0, 1, 2],
                    "grid.n_patterns": [6, 9]})
    local, cluster = paths(tmp_path, "local"), paths(tmp_path, "cluster")
    run(cfg, db_path=local["db"], results_dir=local["results"])
    cli.plan(cfg, db=cluster["db"], queue=cluster["queue"])
    with get_context("spawn").Pool(4) as pool:
        pool.map(_work, [(cfg.to_dict(), cluster["queue"],
                          cluster["results"], f"w{i}") for i in range(4)])
    q = WorkQueue(cluster["queue"])
    assert len(q.records()) == len(cfg.points())
    cli.merge(cfg, db=cluster["db"], queue=cluster["queue"])
    assert rows(cluster["db"]) == rows(local["db"])


def test_a_worker_past_its_stop_time_starts_nothing(tmp_path):
    cfg = cfg_of()
    p = paths(tmp_path, "c")
    cli.plan(cfg, db=p["db"], queue=p["queue"])
    assert run_worker(cfg, queue=p["queue"], results=p["results"],
                      stop_after=-1) == {"done": 0, "failed": 0}
    assert cli.status(cfg, queue=p["queue"]) == {
        "planned": 4, "done": 0, "failed": 0, "running": 0, "open": 4}


def test_merge_drops_inits_once_their_points_are_finished(tmp_path):
    cfg = cfg_of(**{"grid.seeds": [0]})
    p = paths(tmp_path, "c")
    cluster_run(cfg, p)
    assert list((tmp_path / "c_queue" / "inits").iterdir()) == []


def test_a_worker_drops_an_init_once_its_points_are_finished(tmp_path):
    """Inits are the bulk of the queue (~200 MB at chi_max 128, D 784): they
    must not pile up until the merge."""
    cfg = cfg_of(**{"grid.seeds": [0, 1]})
    p = paths(tmp_path, "c")
    cli.plan(cfg, db=p["db"], queue=p["queue"])
    run_worker(cfg, queue=p["queue"], results=p["results"], owner="w")
    assert list((tmp_path / "c_queue" / "inits").iterdir()) == []
    assert len(WorkQueue(p["queue"]).records()) == 4
