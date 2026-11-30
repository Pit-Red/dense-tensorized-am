"""Fetch point artifacts that live only on the cluster.

A notebook that opens a missing artifact copies that file from the
cluster checkout to the same relative path. Settings (environment):
DTAM_HOST, the ssh host (default "cluster"); DTAM_REPO, the checkout
relative to the remote home (default "dense-tensorized-am");
DTAM_FETCH_MAX_MB, the largest file fetched (default 10).
"""

import os
import shlex
import subprocess
from pathlib import Path


def fetch_artifact(path, host=None, repo=None, max_mb=None):
    """Make `path` (relative to the repository root) exist locally, copying
    it from the cluster checkout if it does not. Returns the path."""
    local = Path(path)
    if local.exists():
        return path
    if local.is_absolute():
        raise FileNotFoundError(
            f"{path} is missing and, being absolute, has no counterpart on "
            "the cluster")
    host = host or os.environ.get("DTAM_HOST", "cluster")
    repo = repo or os.environ.get("DTAM_REPO", "dense-tensorized-am")
    if max_mb is None:
        max_mb = float(os.environ.get("DTAM_FETCH_MAX_MB", 10))
    source = f"{repo}/{local.as_posix()}"

    # -L: results/ may be a link to cluster storage.
    stat = subprocess.run(
        ["ssh", host, f"stat -L -c %s {shlex.quote(source)}"],
        capture_output=True, text=True)
    if stat.returncode != 0:
        raise FileNotFoundError(
            f"{path} is missing here and on {host}:{source} "
            f"({stat.stderr.strip()})")
    size = int(stat.stdout.split()[0])
    if size > max_mb * 1e6:
        raise RuntimeError(
            f"{host}:{source} is {size / 1e6:.1f} MB, over the {max_mb:g} MB "
            "limit (raise DTAM_FETCH_MAX_MB to fetch it)")

    local.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["rsync", "-a", f"{host}:{source}", str(local)],
                   check=True)
    return path


def available(path):
    """Whether `path` is here or could be fetched; a missing local file is
    fetched. False only when the cluster lacks it too."""
    try:
        fetch_artifact(path)
    except FileNotFoundError:
        return False
    return True
