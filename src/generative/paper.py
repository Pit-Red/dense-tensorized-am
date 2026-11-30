"""Aggregation for the paper's figures: seeds, chi / K, and dense pairing.

Metrics are seed means with a 95% Student t interval. MPS runs are read
against chi / K and chi_eff / K = max_bond / K; a run whose max bond is
below chi_max is `saturated`. Each MPS run is paired with its dense twin
at the same (beta, K, seed).
"""

import numpy as np
import pandas as pd
from scipy import stats

PAIR_KEYS = ["beta", "n_patterns", "seed"]


def with_chi_fraction(frame):
    """Add chi_frac, chi_eff_frac and saturated to MPS rows."""
    frame = frame.copy()
    k = frame["n_patterns"].astype(float)
    frame["chi_frac"] = frame["chi_max"] / k
    frame["chi_eff_frac"] = frame["max_bond"] / k
    frame["saturated"] = frame["max_bond"] < frame["chi_max"]
    return frame


def _interval(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    n = len(values)
    if n == 0:
        return np.nan, np.nan, np.nan, 0
    mean = float(values.mean())
    if n == 1:
        return mean, np.nan, np.nan, 1
    half = stats.t.ppf(0.975, n - 1) * values.std(ddof=1) / np.sqrt(n)
    return mean, mean - half, mean + half, n


def seed_summary(frame, by, metrics):
    """Mean and 95% t interval over seeds, one row per `by` group.

    Missing values (a metric that was NULL for a run) are dropped per metric,
    and `<metric>_n` says how many seeds remain; `n_seeds` counts the runs.
    """
    rows = []
    for key, group in frame.groupby(by, sort=True, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(by, key), n_seeds=len(group))
        for metric in metrics:
            mean, lo, hi, n = _interval(group[metric])
            row.update({f"{metric}_mean": mean, f"{metric}_lo": lo,
                        f"{metric}_hi": hi, f"{metric}_n": n})
        rows.append(row)
    return pd.DataFrame(rows)


def pair_with_dense(mps, dense, metrics):
    """Each MPS run joined to its dense twin on (beta, K, seed).

    Adds <metric>_dense and <metric>_gap = MPS minus dense. Runs without a
    twin are dropped -- twins.check_twins guarantees there are none in the
    paper's configs.
    """
    right = dense[PAIR_KEYS + list(metrics)].rename(
        columns={m: f"{m}_dense" for m in metrics})
    paired = mps.merge(right, on=PAIR_KEYS, how="inner")
    for m in metrics:
        paired[f"{m}_gap"] = paired[m] - paired[f"{m}_dense"]
    return paired
