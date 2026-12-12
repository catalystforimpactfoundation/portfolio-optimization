import numpy as np
import pandas as pd
import pytest

from src.data import clean_prices


def _prices(n=30):
    idx = pd.bdate_range("2019-12-02", periods=n)
    rng = np.random.default_rng(0)
    base = 100 * np.exp(np.cumsum(rng.normal(0, 0.005, n)))
    return pd.DataFrame({"OK": base, "GOLD": base * 1.5}, index=idx)


def test_clean_series_is_unchanged():
    px = _prices()
    pd.testing.assert_frame_equal(clean_prices(px), px)


def test_temporary_100x_glitch_is_removed():
    """Mirrors GOLDBEES.NS: price printed 100x too low for a few days, then restored."""
    px = _prices()
    good = px["GOLD"].copy()
    px.iloc[10:13, px.columns.get_loc("GOLD")] /= 100
    out = clean_prices(px)
    assert out["GOLD"].pct_change().abs().max() < 0.05
    assert out["GOLD"].iloc[10] == pytest.approx(good.iloc[9])  # last good price carried
    assert out["GOLD"].iloc[13] == pytest.approx(good.iloc[13])  # real price restored
    pd.testing.assert_series_equal(out["OK"], px["OK"])  # other columns untouched


def test_permanent_jump_raises_instead_of_hiding():
    px = _prices()
    px.iloc[15:, px.columns.get_loc("GOLD")] /= 100  # unadjusted split, never reverses
    with pytest.raises(ValueError, match="unpaired"):
        clean_prices(px)


def test_jumps_that_do_not_cancel_raise():
    px = _prices()
    px.iloc[10:13, px.columns.get_loc("GOLD")] /= 100
    px.iloc[13:, px.columns.get_loc("GOLD")] *= 3  # comes back at the wrong level
    with pytest.raises(ValueError, match="do not cancel"):
        clean_prices(px)


def test_large_but_real_move_is_kept():
    px = _prices()
    px.iloc[10:, px.columns.get_loc("OK")] *= 0.72  # a -28% day, like March 2020
    pd.testing.assert_frame_equal(clean_prices(px), px)
