"""Download adjusted prices. Raw files are not committed; run this script instead."""
import os

import pandas as pd
import yfinance as yf

# Replace with your own universe (15-30 liquid names). Nifty 50 examples:
TICKERS = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
    "HINDUNILVR.NS", "ITC.NS", "SBIN.NS", "BHARTIARTL.NS", "KOTAKBANK.NS",
    "LT.NS", "AXISBANK.NS", "ASIANPAINT.NS", "MARUTI.NS", "SUNPHARMA.NS",
    "NESTLEIND.NS", "TITAN.NS", "ULTRACEMCO.NS", "WIPRO.NS", "GOLDBEES.NS",
]


def download_prices(tickers=TICKERS, start="2012-01-01", end=None, path="data/prices.csv"):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    px = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)["Close"]
    px = px.dropna(axis=1, thresh=int(0.95 * len(px))).ffill().dropna()
    px.to_csv(path)
    return px


def load_prices(path="data/prices.csv"):
    return pd.read_csv(path, index_col=0, parse_dates=True)


if __name__ == "__main__":
    print(download_prices().shape)
