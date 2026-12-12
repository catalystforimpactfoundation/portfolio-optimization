"""One-command run: python run.py   (add --synthetic to test without internet)"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src import optimizer as opt, metrics, backtest as bt, report

RF = 0.065  # replace with the 91-day T-bill average over your sample
np.random.seed(42)
os.makedirs("results", exist_ok=True)


def get_prices():
    if "--synthetic" in sys.argv:
        idx = pd.bdate_range("2012-01-01", periods=2500)
        mu = np.random.uniform(0.05, 0.18, 12) / 252
        A = np.random.randn(12, 12) * 0.004
        r = np.random.randn(len(idx), 12) @ A + mu
        return pd.DataFrame(100 * np.exp(np.cumsum(r, axis=0)), index=idx,
                            columns=[f"A{i}" for i in range(12)])
    from src.data import load_prices, download_prices
    try:
        return load_prices()
    except FileNotFoundError:
        return download_prices()


prices = get_prices()
logret = np.log(prices).diff().dropna()

# 1) In-sample efficient frontier
mu, cov = opt.estimate_inputs(logret)
vols, rets, _ = opt.efficient_frontier(mu, cov)
w_ms, w_mv = opt.max_sharpe(mu, cov, RF), opt.min_variance(cov)
rand = np.random.dirichlet(np.ones(len(mu)), 3000)
plt.figure(figsize=(8, 5))
plt.scatter([np.sqrt(w @ cov @ w) for w in rand], rand @ mu, s=4, alpha=.3, label="Random portfolios")
plt.plot(vols, rets, "k-", label="Efficient frontier")
for w, lab, c in [(w_ms, "Max Sharpe", "r"), (w_mv, "Min variance", "g")]:
    plt.scatter(np.sqrt(w @ cov @ w), w @ mu, c=c, s=80, marker="*", label=lab)
plt.xlabel("Volatility"); plt.ylabel("Expected return"); plt.legend(); plt.tight_layout()
plt.savefig("results/efficient_frontier.png", dpi=150)

# 2) Out-of-sample backtest
strategies = {
    "Equal weight": bt.equal_weight,
    "Min var (shrunk)": bt.make_min_var(True),
    "Max Sharpe (sample cov)": bt.make_max_sharpe(False, rf=RF),
    "Max Sharpe (shrunk, 20% cap)": bt.make_max_sharpe(True, 0.20, RF),
}
ret, turn = bt.run_backtest(prices, strategies, lookback=756, rebalance=63, cost_bps=10)
table = metrics.summary(ret, turn, RF).round(3)
print(table)
table.to_csv("results/backtest_summary.csv")
md = report.table_to_markdown(table)
open("results/backtest_summary.md", "w", encoding="utf-8").write(md + "\n")
if "--synthetic" not in sys.argv:
    # Real run: write the numbers straight into the README results table.
    if report.update_readme("README.md", md):
        print("README.md results table updated.")
    print("NEXT: replace the Headline finding (top of README) and the Interpretation "
          "paragraph with your own conclusions, then commit.")
else:
    print("Synthetic run: README not modified (synthetic numbers are not results).")
(1 + ret).cumprod().plot(figsize=(9, 5), title="Out-of-sample growth of 1 (net of 10 bps costs)")
plt.tight_layout(); plt.savefig("results/equity_curves.png", dpi=150)
