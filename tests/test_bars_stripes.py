import numpy as np
import pytest

from src.patterns.bars_stripes import (BAR, BOTH, STRIPE, bars_and_stripes,
                                       is_bars_stripes, n_bars_stripes)


@pytest.mark.parametrize("side", [2, 3, 4, 6])
def test_every_pattern_once_as_spins(side):
    patterns, _ = bars_and_stripes(side)
    assert patterns.shape == (2 ** (side + 1) - 2, side * side)
    assert patterns.shape[0] == n_bars_stripes(side)
    assert patterns.dtype == np.float64
    assert set(np.unique(patterns)) == {-1.0, 1.0}
    assert len(np.unique(patterns, axis=0)) == len(patterns)


def test_stripes_have_constant_rows_and_bars_constant_columns():
    patterns, labels = bars_and_stripes(4)
    grids = patterns.reshape(-1, 4, 4)
    rows_constant = (grids == grids[:, :, :1]).all(axis=(1, 2))
    cols_constant = (grids == grids[:, :1, :]).all(axis=(1, 2))
    assert (rows_constant[labels == STRIPE]).all()
    assert (cols_constant[labels == BAR]).all()
    assert (rows_constant & cols_constant)[labels == BOTH].all()
    # 2^n - 2 of each, plus the two uniform grids, which are both.
    assert np.bincount(labels).tolist() == [14, 14, 2]


def test_the_dataset_is_valid_and_noise_mostly_is_not():
    patterns, _ = bars_and_stripes(4)
    assert is_bars_stripes(patterns, 4).all()
    noise = np.random.default_rng(0).choice([-1.0, 1.0], size=(200, 16))
    assert is_bars_stripes(noise, 4).mean() < 0.05


def test_one_flipped_pixel_breaks_a_pattern():
    patterns, _ = bars_and_stripes(3)
    broken = patterns.copy()
    broken[:, 4] *= -1
    assert not is_bars_stripes(broken, 3).any()
    assert is_bars_stripes(patterns[0], 3) is True


def test_a_side_below_two_is_rejected():
    with pytest.raises(ValueError, match="side"):
        bars_and_stripes(1)
