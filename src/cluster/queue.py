"""A work queue on a shared file system, for many Slurm tasks at once.

Workers coordinate through one directory:

    plan.json           the points to run, most expensive first
    claims/<name>       who is working on a point or an init
    records/<key>.json  one finished point, done or failed
    inits/<key>.npz     a cached stage-1 init, shared by the cutoffs

Claims are created with O_CREAT | O_EXCL (atomic), and kept alive by a
heartbeat; a claim untouched for stale_after seconds may be taken over,
via a rename so only one worker wins. Files are written under a temporary
name and moved into place. SQLite is only touched by the merge step, since
its locking is unreliable on parallel file systems.
"""

import json
import os
import socket
import time
import uuid

import numpy as np

from src.generative.config import Point
from src.tn.core import TensorTrain

STALE_AFTER = 600.0     # seconds without a heartbeat before a claim is free


def _json_default(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    raise TypeError(f"not JSON serialisable: {type(value).__name__}")


def default_owner():
    """host:pid, plus the Slurm job and task when there is one."""
    job = os.environ.get("SLURM_JOB_ID")
    task = os.environ.get("SLURM_ARRAY_TASK_ID",
                          os.environ.get("SLURM_PROCID"))
    tag = f"{socket.gethostname()}:{os.getpid()}"
    if job:
        tag += f":job{job}" + (f".{task}" if task is not None else "")
    return tag


class WorkQueue:
    """One experiment's queue directory; see the module docstring."""

    def __init__(self, root, owner=None, stale_after=STALE_AFTER):
        self.root = str(root)
        self.owner = owner or default_owner()
        self.stale_after = float(stale_after)
        self._held = set()
        for sub in ("claims", "records", "inits"):
            os.makedirs(os.path.join(self.root, sub), exist_ok=True)

    # ------------------------------------------------------------ files

    def _atomic_write(self, path, write):
        tmp = f"{path}.{uuid.uuid4().hex}.tmp"
        with open(tmp, "wb") as handle:
            write(handle)
        os.replace(tmp, path)

    # ------------------------------------------------------------ plan

    def plan_path(self):
        return os.path.join(self.root, "plan.json")

    def write_plan(self, points):
        payload = json.dumps([list(p) for p in points]).encode()
        self._atomic_write(self.plan_path(), lambda h: h.write(payload))

    def read_plan(self):
        if not os.path.exists(self.plan_path()):
            raise FileNotFoundError(
                f"no plan in {self.root}: run `python -m src.cluster plan "
                "CONFIG` first")
        with open(self.plan_path()) as handle:
            return [Point(*p) for p in json.load(handle)]

    # ------------------------------------------------------------ claims

    def claim_path(self, name):
        return os.path.join(self.root, "claims", name)

    def try_claim(self, name):
        """Take `name` if free or stale; True when this worker now owns it."""
        path = self.claim_path(name)
        for _ in range(2):
            try:
                fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                if not self._take_over_stale(path):
                    return False
                continue
            with os.fdopen(fd, "w") as handle:
                handle.write(self.owner)
            self._held.add(name)
            return True
        return False

    def _take_over_stale(self, path):
        try:
            age = time.time() - os.path.getmtime(path)
        except FileNotFoundError:
            return True                       # released meanwhile: retry
        if age < self.stale_after:
            return False
        try:
            os.rename(path, f"{path}.stale.{uuid.uuid4().hex}")
        except FileNotFoundError:
            return False                      # another worker won the rename
        return True

    def claim_owner(self, name):
        try:
            with open(self.claim_path(name)) as handle:
                return handle.read()
        except FileNotFoundError:
            return None

    def is_claimed(self, name):
        """Claimed by a live worker (a stale claim does not count)."""
        try:
            age = time.time() - os.path.getmtime(self.claim_path(name))
        except FileNotFoundError:
            return False
        return age < self.stale_after

    def release(self, name):
        self._held.discard(name)
        try:
            os.remove(self.claim_path(name))
        except FileNotFoundError:
            pass

    def heartbeat(self):
        """Refresh every claim this worker holds."""
        for name in list(self._held):
            try:
                os.utime(self.claim_path(name))
            except FileNotFoundError:
                self._held.discard(name)

    # ------------------------------------------------------------ records

    def record_path(self, point):
        return os.path.join(self.root, "records", point.key() + ".json")

    def is_finished(self, point):
        return os.path.exists(self.record_path(point))

    def write_record(self, record):
        point = record["point"]
        payload = json.dumps({
            "point": list(point), "status": record["status"],
            "fields": record["fields"],
            "artifact_path": record["artifact_path"],
            "error": record["error"]}, default=_json_default).encode()
        self._atomic_write(self.record_path(point),
                           lambda h: h.write(payload))

    def records(self):
        out = []
        directory = os.path.join(self.root, "records")
        for name in sorted(os.listdir(directory)):
            if not name.endswith(".json"):
                continue
            with open(os.path.join(directory, name)) as handle:
                record = json.load(handle)
            record["point"] = Point(*record["point"])
            out.append(record)
        return out

    def clear_failed(self):
        """Delete failed records so the next workers retry those points."""
        cleared = 0
        for record in self.records():
            if record["status"] == "failed":
                os.remove(self.record_path(record["point"]))
                cleared += 1
        return cleared

    # ------------------------------------------------------------ inits

    def init_path(self, key):
        return os.path.join(self.root, "inits", key + ".npz")

    def save_init(self, key, train, seconds=None):
        """Cache a stage-1 init, with the seconds it took (init_s)."""
        sites = {f"site{k}": a for k, a in enumerate(train.sites)}
        sites["seconds"] = np.array(np.nan if seconds is None else seconds)
        self._atomic_write(self.init_path(key),
                           lambda h: np.savez(h, **sites))

    def load_init(self, key):
        try:
            with np.load(self.init_path(key)) as stored:
                n_sites = sum(f.startswith("site") for f in stored.files)
                return TensorTrain([stored[f"site{k}"]
                                    for k in range(n_sites)])
        except FileNotFoundError:
            return None

    def init_seconds(self, key):
        """How long the cached init took to build, or None."""
        try:
            with np.load(self.init_path(key)) as stored:
                seconds = float(stored["seconds"])
        except (FileNotFoundError, KeyError):
            return None
        return None if np.isnan(seconds) else seconds

    def drop_init(self, key):
        try:
            os.remove(self.init_path(key))
        except FileNotFoundError:
            pass
