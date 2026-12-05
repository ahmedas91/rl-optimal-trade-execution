# Presentation notes: Optimal Trade Execution Under Changing Liquidity

Group 5: Ahmad Mohammad, Luciano Handal, Robert Scott. 20 minutes of presentation, then 5 minutes of questions.

The notebook is the presentation. It has 16 sections in three parts, one part per presenter; each part starts with a banner cell. Supporting code starts collapsed; expand a cell only when a question asks about it. Explain the displayed findings rather than reading paragraphs aloud.

## Who presents what

Each presenter should be able to explain every code cell in their part line by line. Fill in the names.

| Part | Sections | Presenter | Backup for questions |
| --- | --- | --- | --- |
| 1 | 1–6: problem, environment, method | | |
| 2 | 7–11: convergence and demo, policy, baselines, sensitivity | | |
| 3 | 12–16: risk, lessons, conclusions, requirements, market extension | | |

**Handoffs.** Presenter 1 ends section 6 with "we now have the optimal policies; let's see how they were found and how they behave." Presenter 2 ends section 11 with "adapting pays only in some settings, and even then not on every path," which leads into section 12.

## Part 1 (0:00–6:30): problem, environment and method

**0:00–1:00, Section 1. Problem.** Buy 10 lots in five periods; cost per trade is $a^2/L$. Quadratic cost means splitting is cheap and big trades are expensive. The question: does reacting to observed liquidity beat an equal split (TWAP)? State the answer up front: not in the base case.

**1:00–2:30, Section 2. Environment.** Walk the specification table: state $(\tau, q, l)$, action 0 to $q$ (forced in the last period), reward $-a^2/L$, regime stays with probability 0.8.

**2:30–3:30, Section 3. Gymnasium environment.** Use the hand-picked walkthrough to show one transition and the rejected illegal trade. Mention that the environment passes `check_env`.

**3:30–5:00, Section 4. Value iteration.** Show the Bellman equation and point to the one line in `bellman_backup` that implements it. Explain why it stops after six sweeps with discount factor 1: every transition lowers $\tau$, so sweep $k$ makes the $\tau = k$ layer exact.

**5:00–6:00, Section 5. Q-learning.** Same table shape, learns from `env.step` only, optimistic start at 0, $\varepsilon$ from 1.0 to 0.05, step size $1/N^{0.8}$. Results come in section 7.2.

**6:00–6:30, Section 6. Computing the policies.** One sentence: the optimal policies for liquidity ratios 1, 2 and 4 and the 10,000 shared liquidity paths are computed once here and saved, so every later section uses the same results.

## Part 2 (6:30–13:30): convergence, demonstration, policy, baselines, sensitivity

**6:30–8:30, Section 7. Convergence.**
- 7.1: the largest value change per sweep (100, 47.5, 30.4, 22.2, 17.3, then 0).
- 7.2: Q-learning reproduces the base-case result exactly. At ratio 4, two of five seeds are exactly optimal and three are 0.035% worse because of one near-tie state worth 0.05. Training cost tracks $\varepsilon$; off-path agreement is about 82% because those states are rarely visited.

**8:30–9:30, Section 8. Agent demonstration.** The saved policy is read back from CSV and run in the environment. Show the ratio-4 episode on the changing path (7.50 against TWAP's 11.00) and the all-low path, where adapting costs more (22 against 20). Mention that the learned agent makes the same trades on the changing path.

**9:30–11:00, Section 9. Policy.** Boxed cells are the states actually reached; all prescribe 2 lots. Off the path the policy is $\lfloor q/\tau \rfloor$ in low liquidity and $\lceil q/\tau \rceil$ in high liquidity.

**11:00–12:00, Section 10. Baselines.** Optimal and TWAP both cost 15; buying all at once costs 75. The first-trade comparison in 10.1 explains the null result: moving one lot costs more now than it saves later.

**12:00–13:30, Section 11. Sensitivity.**
- 11.1: only at ratio 4 does adapting change the first trade (1 lot in low, 3 in high) and save 4.95%.
- 11.2: a trader who knew the whole path would save only 3.0% in the base case, so the null result is not a solver failure. At ratio 4, foresight saves 16.7% and the optimal policy captures about 30% of it.
- 11.3: persistence matters most (19.6%, 4.9%, 0% at ratio 4 with 10 lots as persistence rises). More lots help, with diminishing returns. The base case sits in the unfavorable corner.

## Part 3 (13:30–20:00): risk, lessons, conclusions, requirements, market extension

**13:30–14:30, Section 12. Pathwise risk.** A lower mean is not a lower cost on every path: at ratio 4 the optimal policy loses to TWAP on 40.8% of paths, although the mean saving is clearly positive.

**14:30–16:00, Section 13. Lessons.** The 11-versus-9 example: moving one lot from 5 to 6 costs 11 more today and saves 9 later, so it pays only if today is at least 22% more liquid. Close with the line: adapting to liquidity is worth only as much as the forecast of liquidity.

**16:00–17:00, Section 14. Conclusions.** Name the key findings briefly and one limitation: a small, known model with constant prices.

**17:00–17:30, Section 15. Requirements.** Locked environment with uv, one-time market-data download, about three minutes to run.

**17:30–20:00, Section 16. SPY and NVDA.** Explain relative volume (today's volume over the median of the previous 20 days) and the two regimes around 1. Then three points:
- **Calibration:** real regimes persist only 62–70% of the time (0.8 in the synthetic model). The liquidity contrast is about 1.5 if you know today's regime, but only 1.12–1.16 if you know yesterday's.
- **Result:** the realistic policy is TWAP, in the December order and in 55 of 56 backtest windows. Look-ahead would have saved about 3.5% on average and foresight about 7.7%, so the value is in knowing today's volume.
- **Why:** ten times finer lots raise the realistic saving only to 0.2–0.4%; the policy would need a same-day contrast of about 2 to 2.25 before deviating. The constraint is information, not lot size.

## What each code cell does

### Part 1

- **Setup (top cell).** Imports, seed 32020, number of paths, tolerance, figure helper `finish`, and consistent colors per policy.
- **Section 2: `ExecutionParams`, `liquidity_matrix`, `trade_cost`, `legal_actions`.** The model in four small pieces. A frozen dataclass means every variant (other ratio, lot size, persistence) is built with `replace(BASE, ...)`.
- **Section 3: `TradeExecutionEnv`, `rollout`.** The Gymnasium environment. `reset` can replay a fixed liquidity path so that two policies face identical liquidity. Liquidity moves only if the order is unfinished. Illegal trades raise an error rather than being clipped. `rollout` runs one episode with a policy table and returns a per-period log.
- **Section 4: `bellman_backup`.** One synchronous sweep: for each $(\tau, q, l)$ it vectorizes over all legal trades $a$. `V[tau - 1, q - a] @ M[l]` is the expected next value over next-period regimes.
- **Section 4: `value_iteration`.** Repeats sweeps until the largest change is below $10^{-8}$. The tie rule: `near_best` marks every trade within $10^{-9}$ of the best, and `argmax` on a boolean array returns the first `True`, which is the smallest such trade.
- **Section 5: `greedy_policy`, `q_learning`.** The agent's only interface is `env.reset` and `env.step`; it reads legal trades from `info["action_mask"]`. The update line is the Q-learning rule with discount factor 1; when the order completes, the target is the reward alone. Greedy snapshots every 2,000 episodes give the learning curve.
- **Section 6, first cell: policy tools.** `twap_policy` and `immediate_policy` (baselines as policy tables), `evaluate_policy` (the Bellman recursion with the action fixed instead of maximized), `simulate_liquidity_paths` and `run_policy` (the shared paths, and any policy run over all of them at once), `cost_table` and `versus_twap` (exact and simulated costs, paired savings), `reached_states` (the boxed cells), `path_probability` and `with_ratio`.
- **Section 6, second cell: computation.** Draws and saves the 10,000 paths, solves ratios 1, 2 and 4 into `solved`, `exact_rows` and `simulated_rows`, checks the ratio-1 tie rule and the ratio-4 simulated saving, and saves `results/optimal_policy.csv`.

### Part 2

- **Section 7.1.** The convergence figure and table from the sweeps of section 4.
- **Section 7.2: training, summary and learning curves.** Five seeds per ratio; exact cost of each learned policy, agreement with value iteration on and off the optimal path, episodes needed, and the exact cost of each on-path disagreement.
- **Section 8: `load_policy`, `plot_episode`.** Reads the saved CSV back into a policy table and runs it in the environment next to TWAP; 8.2 does the same for the learned agent and finds the paths on which its near-tie mistake matters.
- **Section 9: `draw_grid`.** The policy heatmaps with reached states boxed, and the check that the policy is $\lfloor q/\tau \rfloor$ or $\lceil q/\tau \rceil$.
- **Section 10.** Cost tables, the cost-distribution figure, the three consistency checks, and the first-trade comparison from `bellman_backup`.
- **Section 11.** Ratio tables and figure; `foresight_allocation` and `foresight_costs` (greedy split by marginal cost $(2a+1)/L$, checked against brute force on all 1,001 splits); the 27-case grid with its asserts.

### Part 3

- **Section 12.** Paired savings at ratio 4 and the confidence interval $\bar d \pm 1.96\, s_d / \sqrt{n}$, with $d$ = TWAP cost minus optimal cost on the same path.
- **Section 15.** Prints the operating system, Python and package versions of the run.
- **Section 16: `load_market_data`, `relative_volume`.** Read the cached CSV in `data/market/`, or download from Yahoo Finance on the first run. Relative volume divides each day's volume by the median of the previous 20 days, using `shift(1)` so today's volume is never in its own benchmark.
- **Section 16: `calibrate`, `solve_execution`, `evaluate_execution`.** The transition matrix from consecutive-day regime pairs, $\mathbb{E}[1/\text{rv}]$ per regime, and the Bellman update for any $2\times2$ regime matrix, checked against `value_iteration`.
- **Section 16: `run_order`, rolling backtest, diagnostic cell.** Calibrate on the 252 days before a window, solve the same-day and previous-day models, build the four schedules; repeat over every earlier 30-day window; re-solve with 300 and 1,500 lots and find the contrast at which the realistic policy would leave TWAP.

## Likely technical questions

**Why does value iteration converge in six sweeps if the discount factor is 1?** Time is part of the state and always decreases, so the problem is acyclic. The first sweep makes all $\tau = 1$ values exact, the second all $\tau = 2$ values, and so on. After five sweeps everything is exact; the sixth changes nothing and triggers the stopping rule. It is equivalent to backward induction.

**Why is the base-case optimal policy exactly TWAP?** Trades are whole lots. Starting in high liquidity, buying 3 instead of 2 costs 2.5 more now but saves only about 2.39 later in expectation; starting in low liquidity, buying 1 instead of 2 saves 3 now but adds about 3.52 later. Both deviations raise expected cost, so the policy stays at 2.

**But the heatmap shows the policy depends on liquidity.** Only in states the policy never reaches. When $q$ is not divisible by $\tau$, it rounds down in low liquidity and up in high liquidity. From the start, $q = 2\tau$ holds every period, so the two roundings coincide.

**Why use the same 10,000 paths for every policy?** Common random numbers: the difference between two policies is measured on identical liquidity, which removes most of the noise from the comparison and allows a paired confidence interval.

**The optimal policy loses to TWAP on 41% of paths. How is it optimal?** It minimizes expected cost, not cost on every path. It front-loads in high liquidity; if liquidity then drops, it may pay more than TWAP. Averaged over paths with their probabilities, it is cheaper.

**Why is the greedy foresight split exact?** Costs are separable across periods and convex in each period's trade, so the marginal cost of one more lot in a period only rises. Assigning each lot to the currently cheapest period is then optimal (an exchange argument). The notebook also verifies it against brute force on all 32 paths.

**Why does higher persistence reduce the saving?** With persistent liquidity, most orders see one regime throughout, and within a single regime an equal split is optimal. Adapting only helps on paths that switch, and when a switch will happen is unknown to the trader.

**Why is the Q table initialized at 0?** Every reward is at most 0, so 0 is optimistic. An untried trade looks better than any tried one, which pushes the agent to try each legal trade in the states it visits.

**Why the step size $1/N(s,a)^{0.8}$?** Rewards are random because liquidity is random, so a decaying step size averages them out. Exponents between 0.5 and 1 satisfy the usual conditions for convergence (the sum of step sizes diverges, the sum of their squares converges). In preliminary runs, 0.8 gave the most consistent policies across seeds; 1.0 decays too fast and one seed stalled at a worse policy.

**Is using `evaluate_policy` on the Q-learning policies cheating?** No. The model is used only to measure the learned policy, never inside training. Training uses only `env.reset` and `env.step`.

**Why do three Q-learning seeds miss the optimal trade at $(\tau = 2, q = 4, \text{high})$?** The two trades differ by 0.05 in expected cost, but buying 2 there leaves a final cost of 1 or 4 depending on next period's liquidity, a standard deviation of 1.2. Resolving a 0.05 difference against that noise needs far more visits to that state than it gets.

**Why is agreement only about 82% over all states?** States that good policies avoid are visited only during exploration, so their values stay rough. They do not affect the expected cost from the start, which is what the agent is optimizing.

**Why not DQN?** The table has 132 entries; tabular learning is exact in representation. A neural network would add approximation error without adding anything the table cannot represent.

**What would change with permanent impact or price risk?** Permanent impact would make the price depend on past trades, adding a state variable. Price risk with a risk-averse trader (as in Almgren and Chriss) would push trading earlier to reduce exposure. Neither is in this model, by design.

**Why compare percentage reductions in the grid?** Costs scale with the square of the order size, so absolute savings for 50 lots are not comparable with 10 lots. Multiplying both liquidity levels by a constant also leaves percentages unchanged.

**Why SPY rather than the S&P 500 index?** The index is a number, not something you can buy. SPY is the most heavily traded fund that tracks it, so it is what a trader executing "the S&P" would actually buy.

**Why relative volume instead of raw volume?** Raw volume trends over months and jumps around events. Dividing by the trailing 20-day median measures whether today is busy for this security right now, and uses only past data.

**Isn't using today's regime look-ahead bias?** Yes, which is why the same-day policy is labeled look-ahead and treated only as a reference. The realistic policy sees yesterday's regime and uses the calibrated transition matrix to form its expectation for today.

**Why does the previous-day model have a smaller liquidity contrast?** Its cost in each state is an average over today's possible regimes, weighted by how likely each is given yesterday. Unless volume regimes are perfectly persistent, those averages are closer together than the two regimes themselves.

**Why $\mathbb{E}[1/\text{rv}]$ rather than mean relative volume?** The cost is $a^2/\text{rv}$, so the expected cost of a trade is $a^2\,\mathbb{E}[1/\text{rv}]$. Using the mean of rv itself would understate costs on low-volume days.

**Are the backtest windows independent?** Approximately. They do not overlap, but neighboring windows share market conditions and overlapping calibration years, so the confidence interval is a rough guide.

**Did the NVDA stock split affect volume?** NVIDIA split 10-for-1 in June 2024. Yahoo Finance normally reports split-adjusted volume, but check: if the overview table's largest NVDA relative volume falls on June 10, 2024 and is near 10, the volume was not adjusted and earlier volumes should be multiplied by 10.

**What would a real desk do differently?** Use intraday volume forecasts and a volume-participation (VWAP or POV) schedule, a calibrated impact model in basis points, and price risk. This extension tests the idea of the course model on real liquidity, not a production execution algorithm.

**NVDA's volume stayed high for weeks in November. Why didn't the realistic policy buy more?** The policy is calibrated on the previous year, when a high day was followed by another high day only about 62% of the time, and it sees only whether yesterday was above or below the median, not by how much. A day at 6 times the median counts the same as one at 1.1. A continuous volume signal, or a calibration that recognizes volume surges, could react to such a stretch; that is a natural next step.

**The look-ahead policy saved much more in December (8.9% and 13.2%) than the model predicted (3.5% and 2.4%). Is the model wrong?** That window had unusually large volume swings. Over 28 windows the look-ahead saving averages about 3.5%, close to the model's prediction.
