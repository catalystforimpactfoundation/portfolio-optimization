"""Rolling-window backtest with drifting weights and proportional transaction costs.

At each rebalance date, weights are estimated using ONLY data up to that date
(no look-ahead) and applied from the next trading day.
"""
import numpy as np
import pandas as pd
from . import optimizer as opt


def equal_weight(log_ret_window):
    n = log_ret_window.shape[1]
    return np.ones(n) / n


def make_min_var(shrinkage=True, max_weight=1.0):
    def f(window):
        _, cov = opt.estimate_inputs(window, shrinkage)
        return opt.min_variance(cov, max_weight)
    return f


def make_max_sharpe(shrinkage=True, max_weight=1.0, rf=0.065):
    def f(window):
        mu, cov = opt.estimate_inputs(window, shrinkage)
        try:
            return opt.max_sharpe(mu, cov, rf, max_weight)
        except ValueError:  # no asset above rf -> fall back to min variance
            return opt.min_variance(cov, max_weight)
    return f


def run_backtest(prices, strategies, lookback=756, rebalance=63, cost_bps=10):
    """Returns (net daily returns DataFrame, avg turnover per rebalance Series)."""
    simple = prices.pct_change().dropna()
    logret = np.log(prices).diff().dropna()
    dates = simple.index
    results = {name: [] for name in strategies}
    turnovers = {name: [] for name in strategies}
    w_cur = {name: None for name in strategies}

    for start in range(lookback, len(dates), rebalance):
        window = logret.iloc[start - lookback:start]  # strictly before `start`
        block = simple.iloc[start:start + rebalance]
        for name, fn in strategies.items():
            w_new = fn(window)
            w_old = w_cur[name] if w_cur[name] is not None else np.zeros_like(w_new)
            turn = np.abs(w_new - w_old).sum() if w_cur[name] is not None else 1.0
            turnovers[name].append(turn)
            w = w_new.copy()
            rets = []
            for i, (_, r) in enumerate(block.iterrows()):
                pr = float(w @ r.values)
                if i == 0:
                    pr -= turn * cost_bps / 1e4
                rets.append(pr)
                w = w * (1 + r.values) / (1 + pr + (turn * cost_bps / 1e4 if i == 0 else 0))
            w_cur[name] = w
            results[name].append(pd.Series(rets, index=block.index))

    ret = pd.DataFrame({k: pd.concat(v) for k, v in results.items()})
    turn = pd.Series({k: np.mean(v) for k, v in turnovers.items()})
    return ret, turn
