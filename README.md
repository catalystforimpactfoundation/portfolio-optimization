# Portfolio Optimization: Does Markowitz Beat Equal Weight Out of Sample?

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/catalystforimpactfoundation/portfolio-optimization/blob/main/notebooks/01_run_project.ipynb)
[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/catalystforimpactfoundation/portfolio-optimization)

A research project that builds a Markowitz mean-variance optimizer from scratch and tests it honestly: not just "here is the efficient frontier," but "does optimizing actually help once you trade on data you haven't seen yet?"

> **Headline finding:** Out of sample (about 2015–2026, net of 10 bps costs), minimum variance with Ledoit-Wolf shrinkage had the best risk-adjusted result (Sharpe 0.78 vs 0.53 for equal weight), with the same return and about 30% less volatility. Plain max-Sharpe barely beat equal weight (0.57) despite trading about five times as much.

---

## 1. Research question

Mean-variance optimization is the foundation of modern portfolio theory, but it is known to be fragile: small errors in expected returns produce very different "optimal" portfolios. This project tests three things:

1. Does a mean-variance optimized portfolio beat a naive equal-weight portfolio **out of sample**, after transaction costs?
2. Does **Ledoit-Wolf covariance shrinkage** make the optimizer more stable?
3. Does a **maximum weight cap** reduce estimation-error damage?

## 2. Background (the short version)

Given N assets with annualized expected returns **μ** and covariance matrix **Σ**, a portfolio with weights **w** has:

- Expected return: `μₚ = wᵀμ`
- Volatility: `σₚ = √(wᵀΣw)`
- Sharpe ratio: `(μₚ − r_f) / σₚ`

Markowitz's idea: for each target return, find the weights with the lowest variance. Plotting these gives the **efficient frontier**. Two special points on it:

| Portfolio | Objective |
|---|---|
| **Minimum variance** | Lowest possible risk; ignores expected returns entirely |
| **Maximum Sharpe (tangency)** | Best risk-adjusted return relative to the risk-free rate |

## 3. Method

**Data.** Daily adjusted close prices for ~20 Indian equities (Nifty 50 constituents plus a gold ETF) from Yahoo Finance via `yfinance`. Log returns are used for estimation; simple returns for portfolio compounding.

**Data quality.** One early download contained a bad `GOLDBEES.NS` price (about 1% of its true level for a few days in December 2019), which made the minimum-variance portfolio look nearly three times as volatile as it really was. The pipeline now checks for such glitches (`clean_prices` in `src/data.py`): temporary ones are repaired, and anything it cannot explain stops the run with an error.

**Optimization** (`src/optimizer.py`). Convex problems solved with `cvxpy`, all long-only (`w ≥ 0`, `Σw = 1`) with an optional cap `w ≤ c`:
- Minimum variance: minimize `wᵀΣw`
- Target return: minimize `wᵀΣw` subject to `wᵀμ ≥ target`
- Maximum Sharpe: solved via the standard convex reformulation (minimize `yᵀΣy` subject to `(μ − r_f)ᵀy = 1`, then `w = y / Σy`), because the Sharpe ratio itself is not convex.

**Covariance estimation.** Sample covariance vs. Ledoit-Wolf shrinkage, which pulls the noisy sample matrix toward a structured target.

**Backtest** (`src/backtest.py`).
1. At each rebalance date, estimate μ and Σ from the previous **756 trading days (~3 years)** only. No look-ahead.
2. Compute target weights and apply them from the next trading day.
3. Hold for **63 trading days (~3 months)**; weights drift with prices between rebalances.
4. Charge **10 bps** on turnover (`Σ|w_new − w_drifted|`) at each rebalance.
5. Repeat through the full sample.

**Strategies compared**

| Strategy | Covariance | Constraint |
|---|---|---|
| Equal weight (benchmark) | n/a | n/a |
| Min variance | Shrunk | Long-only |
| Max Sharpe | Sample | Long-only |
| Max Sharpe | Shrunk | Long-only, 20% cap |

## 4. Results

*Out-of-sample backtest, about 2015–2026: 3-year estimation window, quarterly rebalancing, 10 bps transaction costs, 6.5% risk-free rate. Returns, volatility and drawdown are fractions (0.142 = 14.2%). Turnover is the fraction of the portfolio traded at each rebalance. Rerunning `python run.py` regenerates this table.*

<!-- RESULTS:START -->
| Strategy | Ann. return | Ann. vol | Sharpe | Max drawdown | Avg turnover / rebalance |
|---|---|---|---|---|---|
| Equal weight | 0.142 | 0.144 | 0.532 | -0.322 | 0.095 |
| Min var (shrunk) | 0.143 | 0.101 | 0.776 | -0.201 | 0.151 |
| Max Sharpe (sample cov) | 0.151 | 0.150 | 0.572 | -0.235 | 0.461 |
| Max Sharpe (shrunk, 20% cap) | 0.157 | 0.144 | 0.643 | -0.260 | 0.375 |
<!-- RESULTS:END -->

![Efficient frontier](results/efficient_frontier.png)
![Out-of-sample equity curves](results/equity_curves.png)

**Interpretation.** The minimum-variance portfolio won on risk-adjusted return: it earned the same return as equal weight (14.3% vs 14.2%) with about 30% less volatility and a much shallower drawdown (-20% vs -32%), lifting the Sharpe ratio from 0.53 to 0.78. It never uses expected returns, the noisiest input, which fits the finding of DeMiguel, Garlappi and Uppal (2009) that optimized portfolios rarely beat equal weight out of sample. Max Sharpe with the plain sample covariance barely improved on equal weight (0.57 vs 0.53) while trading about five times as much (0.46 vs 0.095 of the portfolio per rebalance); 10 bps of costs on that turnover is only about 0.2% a year, so the weak result comes mainly from estimation error, not fees. Adding shrinkage and a 20% weight cap raised the Sharpe ratio to 0.64, gave the highest return of all four (15.7%) and cut turnover by about a fifth (0.46 to 0.38), so these controls helped, although this test changes both at once and cannot say which mattered. These are single-period results with no significance test, so differences of this size could partly be luck.

## 5. Limitations

Being upfront about these is part of the research:

- **Survivorship bias:** the universe uses *today's* index constituents, so stocks that were removed or delisted are missing. This likely flatters strategies that lean on past winners (Titan and Maruti carry large weights in the in-sample max-Sharpe portfolio).
- **Expected-return estimation:** historical mean returns are a very noisy predictor of future returns, and this is the main weakness of mean-variance optimization.
- **Simplified costs:** a flat 10 bps ignores market impact, taxes and bid-ask spreads.
- **Single sample period:** results depend on the market regime covered and may not generalize.
- **No significance test:** with about 12 years of data, Sharpe-ratio gaps of 0.1 to 0.2 can easily arise by chance. A bootstrap test is listed under extensions.
- **Risk-free rate:** a constant rate is used; in reality it varies over time.

## 6. Project structure

```
portfolio-optimization/
├── README.md
├── requirements.txt
├── run.py                 # one-command entry point
├── notebooks/
│   └── 01_run_project.ipynb   # Colab / Codespaces notebook
├── .devcontainer/         # auto-setup for GitHub Codespaces
├── data/                  # prices.csv is generated, not committed
├── src/
│   ├── data.py            # download and load prices
│   ├── optimizer.py       # min-variance, max-Sharpe, efficient frontier
│   ├── backtest.py        # rolling-window backtest with costs
│   ├── metrics.py         # return, vol, Sharpe, drawdown
│   └── report.py          # writes results into this README
├── tests/
│   ├── test_optimizer.py  # weights sum to 1, caps respected, optimality
│   ├── test_data.py       # bad-price detection and repair
│   └── test_report.py     # results-table formatting
└── results/               # generated figures and tables
```

## 7. How to reproduce

```bash
git clone https://github.com/catalystforimpactfoundation/portfolio-optimization.git && cd portfolio-optimization
pip install -r requirements.txt
pytest                       # 12 unit tests
python run.py                # downloads data, runs everything, saves results/
python run.py --synthetic    # offline smoke test with fake data
```

Random seeds are fixed, so results are reproducible for a given data download.

## 8. Possible extensions

- Black-Litterman or shrunk-mean estimates to tame the expected-return problem
- Risk parity and hierarchical risk parity as comparison strategies
- Regime analysis (e.g. COVID crash, 2022 rate cycle)
- Statistical test of whether Sharpe differences are significant (bootstrap)

## 9. References

- Markowitz, H. (1952). *Portfolio Selection*. Journal of Finance.
- Ledoit, O. & Wolf, M. (2004). *A well-conditioned estimator for large-dimensional covariance matrices*. Journal of Multivariate Analysis.
- DeMiguel, V., Garlappi, L. & Uppal, R. (2009). *Optimal Versus Naive Diversification: How Inefficient is the 1/N Portfolio Strategy?* Review of Financial Studies.

---

*Built as a practical project alongside coursework in financial markets and portfolio theory. Author: Wahid.*
