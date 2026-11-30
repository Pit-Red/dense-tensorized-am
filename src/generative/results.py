"""Load generation results for analysis: one DataFrame row per point."""

import sqlite3

import numpy as np
import pandas as pd

from src.generative.remote import fetch_artifact


def load_points(db_path="generation.db", name=None, status="done",
                latest=True):
    """Points of the store, with their experiment's name and hash.

    Args:
        db_path: the store.
        name: restrict to experiments with this name.
        status: "done" (default), "failed", or None for every row.
        latest: with a name, keep only its most recent experiment.
    """
    query = ("SELECT e.name, e.hash, p.* FROM points p "
             "JOIN experiments e ON e.id = p.experiment_id WHERE 1 = 1")
    params = []
    if status is not None:
        query += " AND p.status = ?"
        params.append(status)
    if name is not None:
        query += " AND e.name = ?"
        params.append(name)
        if latest:
            query += (" AND e.id = (SELECT MAX(id) FROM experiments "
                      "WHERE name = ?)")
            params.append(name)
    conn = sqlite3.connect(db_path)
    try:
        return pd.read_sql_query(query, conn, params=params)
    finally:
        conn.close()


def load_artifact(path):
    """A point's .npz artifact as a dict of arrays, fetched from the cluster
    if it is not here (src.generative.remote)."""
    with np.load(fetch_artifact(path), allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}
