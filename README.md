# Optimal Trade Execution Under Changing Liquidity

End-quarter project for **ADSP 32020 Reinforcement Learning** (University of Chicago, MS in Applied Data Science, Autumn 2026, Professor Francisco Azeredo).

**Group 5:** Ahmad Mohammad, Luciano Handal, Robert Scott

## Overview

A trader must buy 10 lots within five periods. Trading is cheaper when the market is liquid, and liquidity switches at random between a low and a high regime. **Does a policy that adapts its trade sizes to the regime cost less than splitting the order equally (TWAP)?**

We write the problem as a finite Markov decision process (MDP), solve it exactly with value iteration, and compare the computed policy with two baselines on the same 10,000 simulated liquidity paths. We then bound the attainable saving with a perfect-foresight benchmark, map when adapting pays across lot size, liquidity persistence and the liquidity ratio, and check whether tabular Q-learning, trained on the environment without the model, finds the same policy. As a real-world extension, we calibrate the model to the daily trading volume of SPY (an S&P 500 ETF) and NVIDIA and test it on real 30-day orders.

The complete project is in [`optimal_trade_execution.ipynb`](optimal_trade_execution.ipynb). [`presentation_notes.md`](presentation_notes.md) provides the 20-minute speaking route for each presenter, code explanations and technical questions.

## Presentation structure

The notebook has 16 sections in three parts, one part per presenter. Supporting code starts collapsed while the outputs remain visible; all source is retained for inspection.

| Part | Sections | Content | Time |
| --- | --- | --- | --- |
| 1 | 1–6 | Problem, environment, Gymnasium environment, value iteration, Q-learning, computing the policies | 6.5 min |
| 2 | 7–11 | Convergence (value iteration and Q-learning), agent demonstration, policy, baselines, sensitivity | 7 min |
| 3 | 12–16 | Pathwise risk, lessons, conclusions, requirements, SPY and NVDA extension | 6.5 min |

Allow the following five minutes for questions. The speaking route for each part is in [`presentation_notes.md`](presentation_notes.md).

**The short answer.** In the base case of our proposal, adapting to liquidity does not help: the optimal policy buys 2 lots in every period, exactly like TWAP. Adapting pays only when liquidity changes often, the order can be adjusted finely, or the liquidity contrast is strong. On real SPY and NVDA volume, a trader who knows only yesterday's volume should also follow TWAP.

## Part 1 · Problem, environment and method (sections 1–6)

### Problem and environment (sections 1–3)

| Element            | Definition                                                                                                                                                                                                                                         |
| ------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| State              | $(\tau, q, l)$: periods remaining $\tau \in \lbrace 1, \dots, 5 \rbrace$, lots remaining $q \in \lbrace 0, \dots, 10 \rbrace$, liquidity regime $l$ (low or high) with liquidity levels $L_{\text{low}} = 1$ and $L_{\text{high}} = 2$ |
| Start              | $\tau = 5$, $q = 10$, regime low or high with probability $0.5$ each                                                                                                                                                                         |
| Action             | $a \in \lbrace 0, 1, \dots, q \rbrace$, the lots bought now; in the last period the only legal action is $a = q$                                                                                                                               |
| Reward             | $r = -a^2 / L_l$, the negative of the temporary market-impact cost, in normalized cost units                                                                                                                                                               |
| Transition         | $q' = q - a$ and $\tau' = \tau - 1$; the regime stays the same with probability $0.8$ and switches with probability $0.2$, whatever the trade                                                                                              |
| Terminal condition | the episode ends when $q = 0$; the terminal value is $0$                                                                                                                                                                                       |

The trader sees the regime, trades at that liquidity, and then the regime moves if the order is unfinished. An episode has at most five trades and four regime moves; buying everything immediately ends it after the first trade.

There are **100 decision states** with positive inventory: $5 \times 10 \times 2$. The positive-horizon tables contain **110 entries** because they also include $q = 0$ terminal entries. The `(6, 11, 2)` arrays add a $\tau = 0$ terminal layer, for **132 entries** in total; positive inventory at $\tau = 0$ is never reached because the last trade is forced. The environment can return a terminal observation with $q = 0$ before the deadline or with $\tau = q = 0$ at the deadline.

The regime is the only source of randomness. The model is fully specified: nothing is estimated from market data, and the price is constant so that timing responds to liquidity, inventory and the deadline without price risk.

### Method (sections 4–6)

- **Solver:** synchronous value iteration with a discount factor of 1 and zero initial values. It stops when the largest change of any state value in a sweep is below $10^{-8}$, which happens after six sweeps: each sweep settles the states with one more period remaining.
- **Model-free comparison:** tabular Q-learning on the Gymnasium environment, using only `reset` and `step`. Its greedy policies are evaluated exactly against value iteration.
- **Computing the policies (section 6):** the optimal policy for liquidity ratios 1, 2 and 4, saved to `results/optimal_policy.csv`, and 10,000 simulated liquidity paths shared by every comparison, saved to `data/liquidity_paths.csv`.

## Part 2 · Convergence, demonstration, policy, baselines and sensitivity (sections 7–11)

### Convergence (section 7)

Value iteration stops after six sweeps: each sweep settles the states with one more period remaining. Tabular Q-learning (5 seeds, 200,000 episodes each, step size $1/N(s,a)^{0.8}$, $\varepsilon$ falling from 1.0 to 0.05) is trained on the Gymnasium environment and evaluated exactly at each checkpoint.

| Liquidity ratio | Learned expected cost (mean of 5 seeds) | Optimal | Agreement on the optimal path | Agreement on all 100 states |
| --------------- | --------------------------------------- | ------- | ----------------------------- | --------------------------- |
| 2               | 15.0000                                 | 15.0000 | 100%                          | 83%                         |
| 4               | 11.8839                                 | 11.8814 | 98%                           | 82%                         |

![Q-learning learning curves at ratio 4 and agreement with the optimal policy](results/figures/q_learning.png)

### Agent demonstration (section 8)

The saved policy is read back from `results/optimal_policy.csv` and run in the Gymnasium environment on hand-picked liquidity paths, next to TWAP and the learned Q-learning agent.

### Policy (section 9)

**The policy depends on liquidity, but not where the order goes.** It spreads the remaining lots evenly, rounding down in low liquidity and up in high liquidity. A 10-lot order over five periods never reaches a state where the two roundings differ; the boxed cells are the states it reaches.

![The computed policy in the base case](results/figures/policy.png)

### Baselines (section 10)

**In the base case, the optimal policy is TWAP.** Both have an expected cost of 15, against 75 for buying all at once.

Expected cost of the whole order, by liquidity ratio:

| Liquidity ratio (high / low) | Optimal policy | TWAP | Buy all at once | Reduction relative to TWAP |
| ---------------------------- | -------------- | ---- | --------------- | -------------------------- |
| 1                            | 20             | 20   | 100             | 0%                         |
| 2 (base case)                | 15             | 15   | 75              | 0%                         |
| 4                            | 11.88          | 12.5 | 62.5            | 4.95%                      |

- **Checks:** exact evaluation of the computed policy gives back the values from value iteration, the vectorized simulator and the Gymnasium environment give the same cost on all 32 possible liquidity paths, and the simulated mean cost is within 4 standard errors of the exact expected cost.

### Sensitivity (section 11)

**Liquidity ratio (11.1).** This figure shows how many more lots the policy buys in high liquidity than in low liquidity. Only at ratio 4 does a reached (boxed) state show a difference.

![Trade in high liquidity minus trade in low liquidity, for liquidity ratios 1, 2 and 4](results/figures/ratio_sensitivity.png)

**Perfect foresight (11.2).** Expected cost if the whole liquidity path were known in advance, the most any policy could save:

| Liquidity ratio | TWAP | Optimal policy | Perfect foresight | Share of attainable saving captured |
| --------------- | ---- | -------------- | ----------------- | ----------------------------------- |
| 1               | 20   | 20             | 20                | n/a                                 |
| 2 (base case)   | 15   | 15             | 14.55             | 0%                                  |
| 4               | 12.5 | 11.88          | 10.42             | 29.7%                               |

**When adapting pays (11.3).** The grid below solves all 27 combinations of lot size (10, 20, 50), persistence (0.5, 0.8, 0.95) and liquidity ratio (1, 2, 4) exactly. The top row is the optimal policy's reduction of expected cost relative to TWAP; the bottom row is the most any policy could save.

![Reduction of expected cost relative to TWAP across lot size, persistence and liquidity ratio](results/figures/sensitivity_grid.png)

## Part 3 · Risk, lessons, conclusions, requirements and market extension (sections 12–16)

### Pathwise risk (section 12)

At ratio 4, the simulated saving averages **0.6178 cost units per path**, with an approximate 95% confidence interval of **0.5803 to 0.6553**. This interval describes uncertainty in the mean saving, not the range of individual outcomes: the optimal policy costs more than TWAP on **40.76%** of the paths. The next figure shows both the total-cost distributions and the paired savings (TWAP cost minus optimal cost).

![Ratio-4 cost distributions and savings relative to TWAP on the same liquidity paths](results/figures/ratio4_cost_distribution.png)

### Lessons (section 13)

**Why an equal split is so hard to beat.** With quadratic cost, uneven trades are expensive: moving one lot from a later day to today pays only if today is clearly more liquid. Adapting is therefore worth only as much as the forecast of liquidity. Knowing the future would help, but the regime the trader can actually observe predicts too little to beat an even split.

### Conclusions (section 14)

- **Base case:** the optimal policy is TWAP, and even perfect foresight would save only 3.0%.
- **When adapting pays:** at ratio 4 the optimal policy saves 4.95%, and with liquidity redrawn every period about 20%. Persistence matters most; larger orders help with diminishing returns.
- **Risk:** at ratio 4 the optimal policy still costs more than TWAP on about 41% of paths.
- **Model-free:** Q-learning recovers the optimal policy on the optimal path without the model.
- **Real data:** on SPY and NVDA, the realistic policy matched TWAP in 55 of 56 backtest windows; knowing each day's volume in advance would have saved about 3.5%.

### Requirements and how to run (section 15)

With [uv](https://docs.astral.sh/uv/):

```
git clone https://github.com/ahmedas91/rl-optimal-trade-execution.git
cd rl-optimal-trade-execution
uv sync
uv run jupyter lab optimal_trade_execution.ipynb
```

`uv sync` creates `.venv` with Python 3.12 and the exact package versions recorded in `uv.lock`. Then run all cells from the top. The notebook needs no GPU. The first run needs an internet connection to download SPY and NVDA prices into `data/market/`; later runs read those files, so commit them after the first run. A full run takes about three minutes on a laptop, almost all of it Q-learning training. The notebook has been run with the locked package versions on Python 3.12 and on Windows 11 with Python 3.14.3; sections 1–15 give identical results in both.

Alternatively, after cloning and entering the repository, use Python 3.12 and pip:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m jupyterlab optimal_trade_execution.ipynb
```

A run rewrites `data/liquidity_paths.csv`, `results/optimal_policy.csv`, `results/sensitivity_grid.csv`, `results/q_learning_policy.csv`, `results/market_backtest.csv` and the figures. The random draws use a fixed seed, so the numbers are the same on every run with the locked package versions.

### Extension: 30-day orders in SPY and NVDA (section 16)

Section 16 replaces the chosen parameters with real data. Liquidity is each day's **relative volume**, its volume divided by the median of the previous 20 trading days; days above 1 are the high regime. On the year before each order we estimate the regime transition matrix and each regime's expected inverse liquidity, then buy 150 lots over 30 trading days (TWAP: 5 a day), with realized cost $\sum_t a_t^2/\text{rv}_t$.

Because a day's volume is not known before trading, the realistic policy sees only **yesterday's** regime; a look-ahead policy that sees today's regime and perfect foresight serve as references. The main test is the order ending December 4, 2026, followed by a rolling out-of-sample backtest over every earlier non-overlapping 30-day window since mid-2023. Prices are downloaded from Yahoo Finance with `yfinance` on the first run and cached in `data/market/`.

| | SPY | NVDA |
| --- | --- | --- |
| Regime persistence, P(stay low) / P(stay high) | 0.70 / 0.64 | 0.68 / 0.62 |
| Liquidity ratio, same-day / previous-day | 1.58 / 1.16 | 1.47 / 1.12 |
| Order of Oct 23 – Dec 4, 2026: saving vs TWAP, previous-day policy | 0% | 0% |
| same-day regime (look-ahead) | 8.9% | 13.2% |
| perfect foresight | 17.7% | 33.8% |
| Backtest, mean of 28 windows: previous-day policy | 0.00% | −0.06% |
| same-day regime (look-ahead) | 3.6% | 3.5% |
| perfect foresight | 7.7% | 7.6% |

Real volume regimes are much less persistent than in the synthetic model, and yesterday's regime says little about today's, so the contrast a trader can act on is small. Even with ten times finer lots, the realistic policy's expected saving would be only 0.2–0.4%. The value lies in knowing the current day's volume, information a daily model does not have.

![The 30-day order ending December 4, 2026: relative volume and each schedule relative to TWAP](results/figures/market_order.png)

![Rolling backtest: saving relative to TWAP in each 30-day window](results/figures/market_backtest.png)

## Repository contents

| Path                                                 | Content                                                                                                 |
| ---------------------------------------------------- | ------------------------------------------------------------------------------------------------------- |
| `optimal_trade_execution.ipynb`                    | The project: model, environment, solver, results and demonstration                                      |
| `presentation_notes.md`                           | Timed speaking route, explanation of every code cell and technical questions                            |
| `data/liquidity_paths.csv`                         | Raw data: the 10,000 simulated liquidity paths, one column per period (0 = low, 1 = high)               |
| `data/market/SPY.csv`, `data/market/NVDA.csv`       | Daily open, high, low, close and volume from Yahoo Finance, June 2022 to December 4, 2026 (created on the first run) |
| `results/optimal_policy.csv`                       | The computed policy and value of every state for liquidity ratios 1, 2 and 4 (regime 0 = low, 1 = high) |
| `results/sensitivity_grid.csv`                     | Exact expected costs and reductions for all 27 combinations of lot size, persistence and liquidity ratio |
| `results/q_learning_policy.csv`                    | The learned greedy policy and learned value of every decision state, for each seed at ratios 2 and 4     |
| `results/market_backtest.csv`                      | Calibration and realized savings for every 30-day window of the SPY and NVDA backtest                     |
| `results/figures/`                                 | Convergence, policies, value functions, baseline costs, ratio sensitivity, ratio-4 costs and savings, perfect foresight, the sensitivity grid, Q-learning curves, the SPY and NVDA order and backtest, and episodes |
| `pyproject.toml`, `uv.lock`, `.python-version` | The Python environment for uv (now including `yfinance`)                                                |
| `requirements.txt`                                 | The same pinned versions for pip, exported from `uv.lock`                                             |

## References

1. Almgren, R. (2012). Optimal trading with stochastic liquidity and volatility. *SIAM Journal on Financial Mathematics*, 3(1), 163–181. https://doi.org/10.1137/090763470
2. Almgren, R., & Chriss, N. (2001). Optimal execution of portfolio transactions. *The Journal of Risk*, 3(2), 5–39. https://doi.org/10.21314/JOR.2001.041
3. Bertsimas, D., & Lo, A. W. (1998). Optimal control of execution costs. *Journal of Financial Markets*, 1(1), 1–50. https://doi.org/10.1016/S1386-4181(97)00012-8
4. Cheridito, P., & Sepin, T. (2014). Optimal trade execution under stochastic volatility and liquidity. *Applied Mathematical Finance*, 21(4), 342–362. https://doi.org/10.1080/1350486X.2014.881005
5. Nevmyvaka, Y., Feng, Y., & Kearns, M. (2006). Reinforcement learning for optimized trade execution. *Proceedings of the 23rd International Conference on Machine Learning*, 673–680. https://doi.org/10.1145/1143844.1143929
6. Puterman, M. L. (1994). *Markov Decision Processes: Discrete Stochastic Dynamic Programming*. Wiley. https://doi.org/10.1002/9780470316887
7. Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.
8. Towers, M., Kwiatkowski, A., Balis, J., et al. (2025). Gymnasium: A standard interface for reinforcement learning environments. *Advances in Neural Information Processing Systems 38*, 163114–163129. https://doi.org/10.52202/085713-4916
9. Azeredo, F. (2026). *Week 5, Lab exercise 03: Optimal control of execution costs*. ADSP 32020 Reinforcement Learning, University of Chicago. Course notes.
10. Rao, A., & Jelvis, T. [*Optimal order execution example*](https://github.com/TikhonJelvis/RL-book/blob/master/rl/chapter9/optimal_order_execution.py). Code accompanying *Foundations of Reinforcement Learning with Applications in Finance*. Conceptual background for the finite-horizon execution formulation.
11. Watkins, C. J. C. H., & Dayan, P. (1992). Q-learning. *Machine Learning*, 8(3–4), 279–292. https://doi.org/10.1007/BF00992698
12. Almgren, R., Thum, C., Hauptmann, E., & Li, H. (2005). Direct estimation of equity market impact. *Risk*, 18(7), 58–62.
13. Aroussi, R. *yfinance: Download market data from Yahoo! Finance's API*. https://github.com/ranaroussi/yfinance

## Use of generative AI

Claude (Anthropic, through Claude Code) assisted with drafting the code, checks, figures, commentary and README on November 17–18, 2026, using the group's project proposal. Claude (Anthropic, in claude.ai) also assisted on December 4, 2026 with the perfect-foresight benchmark, the sensitivity grid, the Q-learning comparison, the related README and notebook text, and `presentation_notes.md`. On December 5, 2026 it assisted with the market-data extension in section 16, and with reorganizing the notebook and this README into three parts.
