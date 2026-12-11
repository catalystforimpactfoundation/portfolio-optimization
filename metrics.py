import numpy as np
import pandas as pd

TRADING_DAYS = 252


def annual_return(r):
    return (1 + r).prod() ** (TRADING_DAYS / len(r)) - 1


def annual_vol(r):
    return r.std() * np.sqrt(TRADING_DAYS)


def sharpe(r, rf=0.065):
    return (annual_return(r) - rf) / annual_vol(r)


def max_drawdown(r):
    wealth = (1 + r).cumprod()
    return (wealth / wealth.cummax() - 1).min()


def summary(returns: pd.DataFrame, turnover: pd.Series = None, rf=0.065):
    out = pd.DataFrame({
        "Ann. return": returns.apply(annual_return),
        "Ann. vol": returns.apply(annual_vol),
        "Sharpe": returns.apply(lambda c: sharpe(c, rf)),
        "Max drawdown": returns.apply(max_drawdown),
    })
    if turnover is not None:
        out["Avg turnover / rebalance"] = turnover
    return out
