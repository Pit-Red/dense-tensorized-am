"""The file-system work queue: atomic claims, stale reclaim, results."""

import os
import time

import numpy as np
import pytest

from src.cluster.queue import WorkQueue
from src.generative.config import Point
from src.tn.core import TensorTrain

P = Point(0.5, 6, 4, None, 0)


def test_a_claim_is_exclusive(tmp_path):
    a, b = WorkQueue(tmp_path, owner="a"), WorkQueue(tmp_path, owner="b")
    assert a.try_claim("point-x")
    assert not b.try_claim("point-x")
    a.release("point-x")
    assert b.try_claim("point-x")


def test_a_stale_claim_is_taken_over(tmp_path):
    """A worker killed at its time limit stops its heartbeat; after
    stale_after seconds its claim is free again."""
    dead = WorkQueue(tmp_path, owner="dead")
    live = WorkQueue(tmp_path, owner="live", stale_after=60)
    assert dead.try_claim("point-x")
    old = time.time() - 120
    os.utime(dead.claim_path("point-x"), (old, old))
    assert live.try_claim("point-x")
    assert live.claim_owner("point-x") == "live"


def test_a_heartbeat_keeps_a_claim_alive(tmp_path):
    a = WorkQueue(tmp_path, owner="a")
    b = WorkQueue(tmp_path, owner="b", stale_after=60)
    a.try_claim("point-x")
    old = time.time() - 120
    os.utime(a.claim_path("point-x"), (old, old))
    a.heartbeat()
    assert not b.try_claim("point-x")


def test_records_round_trip(tmp_path):
    q = WorkQueue(tmp_path, owner="a")
    assert not q.is_finished(P)
    q.write_record({"point": P, "status": "done",
                    "fields": {"n_params": np.int64(12), "max_bond": None,
                               "gen_diversity": np.float64(0.25)},
                    "artifact_path": "res/x.npz", "error": None})
    assert q.is_finished(P)
    (record,) = q.records()
    assert record["point"] == P and record["status"] == "done"
    assert record["fields"] == {"n_params": 12, "max_bond": None,
                                "gen_diversity": 0.25}


def test_failed_records_can_be_cleared_for_a_retry(tmp_path):
    q = WorkQueue(tmp_path, owner="a")
    q.write_record({"point": P, "status": "failed", "fields": {},
                    "artifact_path": None, "error": "boom"})
    assert q.clear_failed() == 1
    assert not q.is_finished(P)


def test_inits_are_saved_exactly(tmp_path):
    q = WorkQueue(tmp_path, owner="a")
    rng = np.random.default_rng(0)
    train = TensorTrain([rng.normal(size=(1, 2, 3)), rng.normal(size=(3, 2, 1))])
    assert q.load_init("k") is None
    q.save_init("k", train)
    loaded = q.load_init("k")
    for x, y in zip(train.sites, loaded.sites):
        np.testing.assert_array_equal(x, y)


def test_the_plan_round_trips(tmp_path):
    q = WorkQueue(tmp_path, owner="a")
    with pytest.raises(FileNotFoundError, match="plan"):
        q.read_plan()
    q.write_plan([P, Point(0.5, 6, None, None, 1)])
    assert q.read_plan() == [P, Point(0.5, 6, None, None, 1)]
