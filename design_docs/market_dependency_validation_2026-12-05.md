# Marketplace independence, dependency and integration validation

Date: December 5, 2026. Base commit: `c8789bf`, including `agent_testing` commit `a615e3e`.
This round validates the existing fixed-quote market only. It implements no dynamic quoting and performs no RL training.

## Summary

- Added 22 dependency, isolation and boundary tests. Together with 13 existing market tests and 30 citation, talent and fixed-strategy tests, all 65 passed.
- Ran 24 mode-integration scenarios and 27 sensitivity scenarios: 51 scenarios of 250 timesteps, or 12,750 steps, plus a separate 250-step same-seed replay. All passed per-step invariant checks.
- The full `test_simulation` suite contains 91 tests with 21 failures. Case-by-case comparison with the saved unmodified `agent_testing` baseline found the identical failure set and no new failures. The full suite must not be described as entirely passing.
- Fixed two configuration-boundary problems and explicitly rejected one unsupported mode combination.

## Six test groups and evidence

| Category | Method | Result |
| --- | --- | --- |
| Ranking dependencies | Hold the candidate set fixed and vary only AC or quote; separately change talent/history while fixing market inputs | Ranking responds to AC/quote; talent/history do not directly change selection |
| Agent independence | Change one agent's quote, budget and price-multiplier dictionary; inspect another agent's state and quote | No accidental sharing of these states observed; competition-driven changes in opportunities remain allowed |
| Legacy/new-market isolation | Toggle legacy scarcity/adaptive/competition/merit parameters; vary new-market parameters in legacy mode | Controlled trajectories unchanged; existing bypass-prevention and legacy-price-table tests also pass |
| Boundaries | Zero budget/supply, empty world, all rejections, invalid quote/AC/budget, different ticks and exception cleanup | Valid boundaries run; invalid inputs raise errors; failed invitations leave no temporary quote |
| Randomness | Same-seed replay, all-zero-AC tie frequencies, sampling frequencies with unequal bucket sizes, separate RNG | Reproducible; no fixed-ID priority detected; sampling is uniform over people rather than over buckets |
| Multi-step integration/sensitivity | Mode/population matrix; vary candidate count, asks, initial supply, budget and release | All 51 scenarios complete and pass per-step accounting and capacity checks |

Independence here primarily means controlled code-level intervention tests, not proof of statistical independence of population variables. Frequency checks use fixed seeds and broad tolerances to detect obvious bucket and fixed-ID bias. Talent may still indirectly affect production, opportunity cost, acceptance and actual review performance; changing talent is not expected to leave the whole world unchanged. AC and historical performance may likewise correlate over long runs.

## Fixes in this round

1. `market_author_max_share=0` is now legal, consistent with per-agent `review_max_share=0`, and means no ownership payment for reviewing. Previously global configuration rejected zero while individual configuration accepted it.
2. `market_candidate_limit=True` is no longer accepted as integer 1 by Python. A genuine positive integer is required.
3. `sampled_bidding + unlimited_review_supply=True` raises an explicit error at environment creation. Synthetic training-paper authors are absent from the real agent roster and are not adapted to the new market; the error must not be deferred until an author-ID lookup fails during matching. No training adapter was added.

Experiment configuration snapshots now include actual seed, population, mode and initialization overrides, preventing module-default RL counts or seeds from being mistaken for actual run inputs.

## Integration-matrix conditions

- Populations: all heuristic, all random, half-and-half; 12 agents per scenario.
- Review paradigms: continuous and discrete.
- Markets: legacy and sampled_bidding.
- Seeds: 11 and 22; 3 x 2 x 2 x 2 = 24 scenarios.
- Two initial papers per agent, zero initial AC, randomized initial writing progress disabled.
- Shared talents enabled via `configure_talents`; explicit synthetic quality/rate pairs use `.8 + .1*(i % 5)`. Quality and rate are deliberately equal within this validation population, which is not evidence of statistical talent independence. This exercises different speed/quality paths rather than reproducing a formal experimental population or the exact defaults.
- Per-agent fixed quotes of 0.25%, 0.5% and 1%, assigned separately from seed and current AC.
- Current default citation network, experience growth and review-quality sampling remain enabled. Publication uses threshold mode and uniform effort targets of 20-20. Actual effort per step depends on rate talent and experience and is not always one.

Every step checks one labour budget per agent, a unique review commitment, consistent two-way state, no self-review, at most one review per paper, finite nonnegative shares summing to one, portfolio AC equalling paper AC, bounded candidate counts and within-budget trades.

Some legacy scenarios complete no reviews while writing and citation accounting continue. This is a behavioural outcome under the current settings and strategies. Operational validity does not require reviews in every scenario and does not imply optimal supply-demand balance or returns.

## Sensitivity: three-seed means

Mixed population, continuous review, new market, 250 steps per scenario, seeds 11/22/33. Each row changes one configuration direction while retaining the same initialization rules. Decisions alter subsequent random trajectories; individual random events need not remain paired.

| Variation | New papers | Completed reviews | Writing share | Mean matched wait | Papers waiting at end |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline: K=5, two initial papers per agent | 136.00 | 157.33 | 88.93% | 1.522 | 0.00 |
| K=1 | 137.00 | 157.33 | 89.43% | 3.821 | 1.67 |
| K=12 | 136.67 | 157.67 | 89.10% | 1.384 | 0.00 |
| Half asks | 136.00 | 158.00 | 89.06% | 1.532 | 0.00 |
| Double asks | 137.33 | 159.67 | 89.24% | 1.140 | 0.67 |
| No initial papers | 136.00 | 132.33 | 90.34% | 0.355 | 0.33 |
| Ten initial papers per agent | 136.67 | 254.33 | 84.61% | 20.577 | 0.00 |
| Zero author budget | 155.67 | 0 | 100% | No trades | 179.00 |
| Authors withhold papers | 155.67 | 0 | 100% | No trades | 0.00 |

Halved asks still round up to price ticks, so transaction prices are not always exactly halved. Waiting covers matched papers only; unmatched counts are also reported to expose survivor bias. Larger startup inventory predictably increases aggregate waits; startup waits must not be interpreted as later new-paper waits.

These are short-run sensitivity observations. Three seeds cannot establish a universally better candidate count or quote. Multi-step behaviour need not be monotonic: more candidates can alter allocation, effort and subsequent paper production.

## Variables and units

| Variable | Category/current default | Units and dependencies |
| --- | --- | --- |
| `market_mechanism` | Mode; legacy | Selects old/new paths; explicitly overridden in experiments |
| `market_candidate_limit` | Configuration; 5 | Maximum people examined per request per step; no replenishment |
| `market_ac_bin_edges` | Index; 1,10,100,1000 | Raw AC; narrows sampling; exact threshold filtered separately |
| `market_min_reviewer_ac` | Request default; 0 | AC; overridable by individual `review_min_ac` |
| `market_default_ask_share` | Quote-policy default; 0.005 | Whole-paper fraction, 0.5%; individual `review_ask` can override |
| `market_author_max_share` | Author budget default; 0.05 | Whole-paper fraction, 5%; legal range [0,1] |
| `market_share_tick` | Precision; 0.0001 | Whole-paper fraction, 0.01 percentage points; asks round up, budgets down |
| `ask_ticks` / `max_ticks` | Derived integers | Number of price units; do not add directly to percentages |
| `academic_capital` | Agent state | Accumulated citation/holding AC, not a spendable cash balance |
| `ac_at_match` | Public-signal snapshot | AC before this step's work; no future performance information |
| `ac / ask_ticks` | Candidate score | With a common tick, equivalent ordering to AC/share |
| `ReviewTrade.score` | Logged score | AC/actual share; differs from the previous row by a fixed tick factor, with identical ranking |
| `agreed_review_share` | Locked contract | Whole-paper fraction; later quotes cannot modify it |
| `request_wait` | Market log | Timestep difference from first request to match; zero means same-step matching |
| `time_on_market_timesteps` | Paper log | First listing to match; can differ from request wait, e.g. after withdrawal |
| `pending_mean_wait` | Per-step statistic | Mean wait of unmatched requests, not completed matches |
| `request_reviews_enabled` | Author strategy; True | Controls review requests, not publication itself |
| `active_review_paper` | Agent state | At most one; no extra labour account |
| `quality_talent` / `rate_talent` | Production state | Affects quality, speed and opportunity cost; cannot directly enter ranking |
| `peer_review_*history` | Historical state | Not directly used for new-market pricing/ranking; legacy may still use it |
| `review_effort_per_timestep` | Base effort; 1 | Actual effort multiplied by sampled speed; shared talents do not imply one effort unit per day |
| `good_faith_review_threshold` | Classification threshold; 3 | Cumulative completed-review effort, not days or certified citation quality |
| `continuous_paper_timesteps` | Fixed-mode target; 50 | Replaced by per-paper targets in current uniform, non-fixed mode |
| `paper_effort_mode/min/max` | uniform, 20/20 | Current target is 20 effort per paper; not old main's fixed 50-step setting |
| `citation_ac_per_new_paper` | Citation budget; 1 | Total AC distributed by each new paper when eligible citation targets exist |
| `market_seed` | RNG input; usually run seed | Controls market sampling/ties; agent behaviour still uses run random state |
| Legacy scarcity/adaptive/merit parameters | Legacy configuration | Not used in the new market's direct pricing/ranking paths |

## Key dependencies when interpreting metrics

The current citation model allocates a fixed total AC budget per new paper. Reviews alter citation weights and wealth distribution without directly expanding that budget. With an initial citable corpus, total AC in this round is approximately new-paper count times the budget. Without initial papers, the earliest papers unable to cite eligible targets do not distribute the full budget. Total AC is therefore not an independent measure of review quality or social value. Added tests verify that each step's capital increase equals the citation budget actually distributed, and disabling citations creates no new AC.

Evaluating improvement still requires author/reviewer net benefits, citation distribution, publication, effort, waiting and concentration against explicit controls. Historical accrual differences from `compare_review_markets.py` must not be treated as actual incremental citation benefits in the current version; this round's script does not use that difference.

## Scope and unsupported cases

- No dynamic quoting, continuous double auction or RL/DQN adapters for the new market.
- No claim that every configuration is stable or trades; validation covers the listed boundaries and 51 scenarios only.
- The simulator uses process-level state such as `Agent.all_papers` and `Agent.all_agents`. Validation covers sequential rebuilding and replay, not isolation between interleaved Environments in one process. Use separate processes for parallel experiments.
- Sensitivity analysis uses small synthetic populations and short runs; it does not replace formal multi-seed economic evaluation.

## Reproduction and artifacts

```powershell
python -m unittest test_market_dependencies test_review_market test_citation_network test_talents test_experience test_fixed_strategy -v
python -m unittest test_simulation
python validate_market_dependencies.py
```

Output: `experiments/market_dependency_validation_2026-12-05/`, including `results.json`, `final_tests.txt`, `regression_comparison.json` and regression/initial-failure logs. Execution does not train policies, overwrite older experiments or publish to the gallery.
