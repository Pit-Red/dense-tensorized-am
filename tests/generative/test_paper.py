import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.generative.paper import pair_with_dense, seed_summary, with_chi_fraction


def frame():
    return pd.DataFrame({
        "beta": [0.2] * 6, "n_patterns": [128] * 3 + [256] * 3,
        "chi_max": [13] * 3 + [26] * 3, "seed": [0, 1, 2] * 2,
        "gen_ratio_median": [0.1, 0.2, 0.3, 0.5, 0.5, 0.5],
        "max_bond": [13, 13, 12, 26, 26, 26]})


def test_seed_summary_is_a_mean_with_a_95_percent_t_interval():
    out = seed_summary(frame(), ["n_patterns"], ["gen_ratio_median"])
    row = out.set_index("n_patterns").loc[128]
    half = stats.t.ppf(0.975, 2) * np.std([0.1, 0.2, 0.3], ddof=1) / 3 ** 0.5
    assert row["gen_ratio_median_mean"] == pytest.approx(0.2)
    assert row["gen_ratio_median_lo"] == pytest.approx(0.2 - half)
    assert row["gen_ratio_median_hi"] == pytest.approx(0.2 + half)
    assert row["n_seeds"] == 3
    # No spread, no interval.
    flat = out.set_index("n_patterns").loc[256]
    assert flat["gen_ratio_median_lo"] == flat["gen_ratio_median_hi"] == 0.5


def test_seed_summary_skips_missing_values_and_counts_what_is_left():
    f = frame()
    f.loc[0, "gen_ratio_median"] = np.nan
    row = seed_summary(f, ["n_patterns"], ["gen_ratio_median"]).set_index(
        "n_patterns").loc[128]
    assert row["gen_ratio_median_mean"] == pytest.approx(0.25)
    assert row["gen_ratio_median_n"] == 2


def test_chi_fraction_nominal_effective_and_saturation():
    f = with_chi_fraction(frame())
    assert f["chi_frac"].tolist() == pytest.approx([13 / 128] * 3
                                                   + [26 / 256] * 3)
    assert f["chi_eff_frac"].iloc[2] == pytest.approx(12 / 128)
    assert f["saturated"].tolist() == [False, False, True] + [False] * 3


def test_pairing_joins_each_run_to_its_dense_twin():
    dense = pd.DataFrame({"beta": [0.2] * 3, "n_patterns": [128] * 3,
                          "seed": [0, 1, 2],
                          "gen_ratio_median": [0.0, 0.0, 0.1]})
    paired = pair_with_dense(frame(), dense, ["gen_ratio_median"])
    assert len(paired) == 3                   # K = 256 has no twin here
    assert paired["gen_ratio_median_dense"].tolist() == [0.0, 0.0, 0.1]
    assert paired["gen_ratio_median_gap"].tolist() == pytest.approx(
        [0.1, 0.2, 0.2])
