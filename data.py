"""Download adjusted prices. Raw files are not committed; run this script instead."""
import os

import numpy as np
import pandas as pd

# Replace with your own universe (15-30 liquid names). Nifty 50 examples:
TICKERS = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
    "HINDUNILVR.NS", "ITC.NS", "SBIN.NS", "BHARTIARTL.NS", "KOTAKBANK.NS",
    "LT.NS", "AXISBANK.NS", "ASIANPAINT.NS", "MARUTI.NS", "SUNPHARMA.NS",
    "NESTLEIND.NS", "TITAN.NS", "ULTRACEMCO.NS", "WIPRO.NS", "GOLDBEES.NS",
]


def clean_prices(px: pd.DataFrame, max_move: float = 0.5, tol: float = 0.2) -> pd.DataFrame:
    """Remove temporary bad prices (data glitches) from a price table.

    A glitch is a huge one-day move (|return| > ``max_move``) that is undone by a
    later move of about the opposite size, e.g. a price printed 100x too low for a
    few days. Those days are replaced by the last good price.

    Anything that does NOT look like a reversed glitch (a single permanent jump, as
    from an unadjusted split, or two jumps that do not cancel) raises ``ValueError``,
    so real problems are never silently hidden. Genuine large moves such as the
    March 2020 crash are well below ``max_move`` and are left untouched.
    """
    px = px.copy()
    rets = px.pct_change()
    for col in px.columns:
        bad = rets.index[rets[col].abs() > max_move]
        if len(bad) == 0:
            continue
        if len(bad) % 2:
            raise ValueError(
                f"{col}: unpaired jump on {[d.date().isoformat() for d in bad]}. "
                "Possible unadjusted split or corporate action: inspect the data."
            )
        for start, end in zip(bad[::2], bad[1::2]):
            factor = (1 + rets.at[start, col]) * (1 + rets.at[end, col])
            if abs(factor - 1) > tol:
                raise ValueError(
                    f"{col}: jumps on {start.date()} and {end.date()} do not cancel out "
                    f"(net factor {factor:.2f}). Inspect the data."
                )
            px.loc[(px.index >= start) & (px.index < end), col] = np.nan
            print(f"clean_prices: {col} bad prices {start.date()} to "
                  f"{(end - pd.Timedelta(days=1)).date()} replaced by last good price")
    return px.ffill()


def download_prices(tickers=TICKERS, start="2012-01-01", end=None, path="data/prices.csv"):
    import yfinance as yf

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    px = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)["Close"]
    px = px.dropna(axis=1, thresh=int(0.95 * len(px))).ffill().dropna()
    px = clean_prices(px)
    px.to_csv(path)
    return px


def load_prices(path="data/prices.csv"):
    return clean_prices(pd.read_csv(path, index_col=0, parse_dates=True))


if __name__ == "__main__":
    print(download_prices().shape)
