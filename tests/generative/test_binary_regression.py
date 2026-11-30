"""The binary pipeline still produces exactly what it did before the circle
energy was added (fixture: make_binary_baseline, recorded first)."""

import json

import numpy as np
import pytest

from tests.generative.make_binary_baseline import FIXTURE, snapshot


def test_binary_pipeline_matches_the_recorded_baseline(tmp_path):
    fields, arrays = snapshot(str(tmp_path))
    with open(FIXTURE + ".json") as handle:
        expected = json.load(handle)
    assert set(expected) <= set(fields)
    for key, want in expected.items():
        for metric, value in want.items():
            got = fields[key][metric]
            if value is None:
                assert got is None, (key, metric)
            else:
                assert got == pytest.approx(value, rel=1e-12, abs=1e-12), \
                    (key, metric)
    with np.load(FIXTURE + ".npz") as recorded:
        for name in recorded.files:
            np.testing.assert_array_equal(arrays[name], recorded[name],
                                          err_msg=name)
