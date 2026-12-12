"""Markowitz mean-variance optimization (long-only, optional weight cap)."""
import numpy as np
import cvxpy as cp
from sklearn.covariance import LedoitWolf

TRADING_DAYS = 252


def estimate_inputs(log_returns, shrinkage=True):
    """Annualized mean vector and covariance matrix from daily log returns."""
    mu = log_returns.mean().values * TRADING_DAYS
    if shrinkage:
        cov = LedoitWolf().fit(log_returns.values).covariance_ * TRADING_DAYS
    else:
        cov = log_returns.cov().values * TRADING_DAYS
    return mu, cov


def _solve(prob, w):
    prob.solve(solver=cp.CLARABEL)
    if w.value is None:
        raise ValueError(f"Optimization failed: {prob.status}")
    return np.clip(w.value, 0, None) / np.clip(w.value, 0, None).sum()


def min_variance(cov, max_weight=1.0):
    n = len(cov)
    w = cp.Variable(n)
    cons = [cp.sum(w) == 1, w >= 0, w <= max_weight]
    return _solve(cp.Problem(cp.Minimize(cp.quad_form(w, cp.psd_wrap(cov))), cons), w)


def target_return(mu, cov, target, max_weight=1.0):
    """Minimum-variance portfolio achieving a given annualized return."""
    n = len(mu)
    w = cp.Variable(n)
    cons = [cp.sum(w) == 1, w >= 0, w <= max_weight, mu @ w >= target]
    return _solve(cp.Problem(cp.Minimize(cp.quad_form(w, cp.psd_wrap(cov))), cons), w)


def max_sharpe(mu, cov, rf=0.065, max_weight=1.0):
    """Tangency portfolio via the standard convex reformulation.

    Minimize y'Σy s.t. (μ - rf)'y = 1, y >= 0, then w = y / sum(y).
    Requires at least one asset with mu > rf. The cap becomes y <= max_weight * k.
    """
    n = len(mu)
    y, k = cp.Variable(n), cp.Variable(nonneg=True)
    cons = [(mu - rf) @ y == 1, cp.sum(y) == k, y >= 0, y <= max_weight * k]
    prob = cp.Problem(cp.Minimize(cp.quad_form(y, cp.psd_wrap(cov))), cons)
    prob.solve(solver=cp.CLARABEL)
    if y.value is None:
        raise ValueError(f"Max-Sharpe failed: {prob.status} (no asset above rf?)")
    return np.clip(y.value, 0, None) / np.clip(y.value, 0, None).sum()


def efficient_frontier(mu, cov, n_points=40, max_weight=1.0):
    """Returns arrays of (volatility, return) along the frontier and the weights."""
    w_min = min_variance(cov, max_weight)
    lo = float(mu @ w_min)
    hi = float(mu.max()) if max_weight >= 1 else float(np.sort(mu)[::-1][: int(np.ceil(1 / max_weight))].mean())
    vols, rets, weights = [], [], []
    for t in np.linspace(lo, hi * 0.999, n_points):
        try:
            w = target_return(mu, cov, t, max_weight)
        except ValueError:
            continue
        weights.append(w)
        rets.append(float(mu @ w))
        vols.append(float(np.sqrt(w @ cov @ w)))
    return np.array(vols), np.array(rets), np.array(weights)
