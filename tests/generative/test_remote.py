import subprocess

import numpy as np
import pytest

from src.generative import remote
from src.generative.results import load_artifact


class FakeSSH:
    """Stands in for subprocess.run: answers stat with `size`, and makes
    rsync write a small archive at its destination."""

    def __init__(self, size=1000, exists=True):
        self.size, self.exists, self.calls = size, exists, []

    def __call__(self, cmd, **kwargs):
        self.calls.append(cmd)
        if cmd[0] == "ssh":
            if not self.exists:
                return subprocess.CompletedProcess(cmd, 1, "", "No such file")
            return subprocess.CompletedProcess(cmd, 0, f"{self.size}\n", "")
        np.savez(cmd[-1], samples=np.ones((2, 3)))
        return subprocess.CompletedProcess(cmd, 0, "", "")


@pytest.fixture
def fake(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    ssh = FakeSSH()
    monkeypatch.setattr(remote.subprocess, "run", ssh)
    return ssh


def test_a_local_artifact_is_not_fetched(fake, tmp_path):
    np.savez(tmp_path / "a.npz", x=np.zeros(1))
    remote.fetch_artifact("a.npz")
    assert fake.calls == []


def test_a_missing_artifact_is_copied_from_the_repository_on_the_host(fake):
    path = "results/generation/x/p.npz"
    remote.fetch_artifact(path, host="h", repo="r")
    stat, rsync = fake.calls
    assert stat[:2] == ["ssh", "h"] and "r/results/generation/x/p.npz" in stat[-1]
    assert rsync[0] == "rsync" and rsync[-2:] == ["h:r/" + path, path]


def test_an_artifact_over_the_limit_is_refused(fake):
    fake.size = 2_000_000
    with pytest.raises(RuntimeError, match="limit"):
        remote.fetch_artifact("p.npz", max_mb=1)
    assert len(fake.calls) == 1   # no rsync


def test_an_artifact_missing_on_the_host_too_is_not_found(fake):
    fake.exists = False
    with pytest.raises(FileNotFoundError):
        remote.fetch_artifact("p.npz")


def test_an_absolute_path_has_no_remote_counterpart(fake, tmp_path):
    with pytest.raises(FileNotFoundError):
        remote.fetch_artifact(str(tmp_path / "p.npz"))


def test_load_artifact_fetches_what_is_missing(fake):
    artifact = load_artifact("results/p.npz")
    assert artifact["samples"].shape == (2, 3)


def test_available_fetches_a_missing_artifact(fake):
    assert remote.available("results/p.npz")
    assert len(fake.calls) == 2


def test_available_is_false_when_the_host_lacks_it_too(fake):
    fake.exists = False
    assert not remote.available("results/p.npz")
