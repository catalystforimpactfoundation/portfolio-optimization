import numpy as np
from src import optimizer as opt

rng = np.random.default_rng(0)
A = rng.normal(size=(6, 6)) * 0.1
COV = A @ A.T + 0.01 * np.eye(6)
MU = rng.uniform(0.05, 0.15, 6)


def test_weights_sum_to_one_and_nonneg():
    for w in (opt.min_variance(COV), opt.max_sharpe(MU, COV, 0.04)):
        assert abs(w.sum() - 1) < 1e-6 and (w >= -1e-8).all()


def test_weight_cap_respected():
    assert opt.max_sharpe(MU, COV, 0.04, max_weight=0.3).max() <= 0.3 + 1e-6


def test_min_var_has_lowest_variance():
    w = opt.min_variance(COV)
    for _ in range(200):
        r = rng.dirichlet(np.ones(6))
        assert w @ COV @ w <= r @ COV @ r + 1e-9


def test_frontier_vol_nondecreasing_in_return():
    v, r, _ = opt.efficient_frontier(MU, COV, 20)
    assert (np.diff(v) >= -1e-6).all()
