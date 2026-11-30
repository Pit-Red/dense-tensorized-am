"""SQLite store for the generation experiment: one row per grid point.

Every metric is a column. Points are keyed by (experiment, beta, K,
chi_max, cutoff, seed) through a COALESCE index, since the dense
reference has null chi_max and cutoff. Recording a point replaces any
earlier row. Only the runner's parent process writes.
"""

import json
import sqlite3

from src.generative.config import Point
from src.generative.evaluate import METRICS

AXES = ("beta", "n_patterns", "chi_max", "cutoff", "seed")


class Store:
    def __init__(self, path="generation.db"):
        self.path = path
        self.conn = sqlite3.connect(path)
        self.conn.execute("PRAGMA journal_mode=WAL")
        metric_columns = ",\n".join(f"{m} REAL" for m in METRICS)
        self.conn.executescript(f"""
            CREATE TABLE IF NOT EXISTS experiments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                hash TEXT NOT NULL UNIQUE,
                config_json TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS points (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                experiment_id INTEGER NOT NULL REFERENCES experiments(id),
                beta REAL NOT NULL,
                n_patterns INTEGER NOT NULL,
                chi_max INTEGER,
                cutoff REAL,
                seed INTEGER NOT NULL,
                status TEXT NOT NULL,
                error TEXT,
                artifact_path TEXT,
                {metric_columns},
                completed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            CREATE UNIQUE INDEX IF NOT EXISTS idx_point ON points(
                experiment_id, beta, n_patterns, COALESCE(chi_max, -1),
                COALESCE(cutoff, -1.0), seed);
        """)
        # A database created before a metric existed lacks its column; add
        # it, so old experiments resume and their old rows read NULL.
        present = {row[1] for row in
                   self.conn.execute("PRAGMA table_info(points)")}
        for metric in METRICS:
            if metric not in present:
                self.conn.execute(
                    f"ALTER TABLE points ADD COLUMN {metric} REAL")
        self.conn.commit()

    def experiment_id(self, cfg):
        """The id of this config's experiment, created on first sight."""
        digest = cfg.compute_hash()
        row = self.conn.execute("SELECT id FROM experiments WHERE hash = ?",
                                (digest,)).fetchone()
        if row:
            return row[0]
        cursor = self.conn.execute(
            "INSERT INTO experiments (name, hash, config_json) VALUES (?, ?, ?)",
            (cfg.name, digest, json.dumps(cfg.to_dict(), sort_keys=True)))
        self.conn.commit()
        return cursor.lastrowid

    def done(self, experiment_id):
        """The Points of this experiment already recorded as done."""
        rows = self.conn.execute(
            f"SELECT {', '.join(AXES)} FROM points "
            "WHERE experiment_id = ? AND status = 'done'", (experiment_id,))
        return {Point(float(b), int(k), None if c is None else int(c),
                      None if x is None else float(x), int(s))
                for b, k, c, x, s in rows}

    def record(self, experiment_id, point, status, fields=None,
               artifact_path=None, error=None):
        """Write one point, replacing any earlier row for it.

        Raises:
            ValueError: for a field that is not a METRICS column.
        """
        fields = dict(fields or {})
        unknown = set(fields) - set(METRICS)
        if unknown:
            raise ValueError(f"unknown metric field(s) {sorted(unknown)}")
        with self.conn:
            self.conn.execute(
                "DELETE FROM points WHERE experiment_id = ? AND beta = ? AND "
                "n_patterns = ? AND chi_max IS ? AND cutoff IS ? AND seed = ?",
                (experiment_id, *point))
            columns = ["experiment_id", *AXES, "status", "error",
                       "artifact_path", *fields]
            values = [experiment_id, *point, status, error, artifact_path,
                      *fields.values()]
            self.conn.execute(
                f"INSERT INTO points ({', '.join(columns)}) VALUES "
                f"({', '.join('?' * len(values))})", values)

    def close(self):
        self.conn.close()
