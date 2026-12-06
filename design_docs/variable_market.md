# Variable reviewer quotes and author budgets

The sampled marketplace now has stateful quoting and author-budget policies.
Legacy remains the default market; enable `sampled_bidding` explicitly.
This extends the existing fixed-strategy agents, not RL training.

## What was fixed and what changed

| Previous behaviour | Current behaviour |
| --- | --- |
| Every seller repeatedly returned an initial quote, normally 0.5% | Each seller owns a quote state, initialized from its strategy and updated from matching outcomes |
| Author requests repeatedly used the same 5% cap as their available budget | The cap remains configurable; requests start at a separate initial budget and increase while waiting |
| Every eligible paper was requested by default | `always` or `budget` release policy is configurable, with the existing per-author withholding hook |
| CLI exposed only the market mechanism | Every `market_*` configuration field is available as a CLI option |
| History recorded only trades and a partial configuration | Full market configuration, advertised quotes and request budgets are exported and restored |

Candidate count, AC bins, minimum AC and price precision were already config
variables. They remain tunable inputs, not learned state. Ownership summing to
one, nonnegative capital, no self-review and one active review are invariants,
not parameters to disable. Numeric rounding tolerances are implementation details.
Historical experiment grids and test fixtures intentionally contain fixed values;
they do not prescribe production quoting behaviour.

## Seller policy

`ReviewSeller` shares the academic agent's time and account. On its first offer,
it converts `review_ask_share(config)` to price ticks and clips it to the adaptive
ask bounds. The agent's `review_ask` is an initial strategy value in adaptive
mode; in fixed mode it remains the directly submitted quote on each turn.

After all matches in a timestep:

- A matched seller raises its next quote by the configured number of ticks.
- An advertised seller facing eligible external demand that was not matched
  lowers its quote by the configured number of ticks.
- A seller that declined an invitation holds its quote, unless it subsequently
  matched another paper. Rejecting an inadequate return must not force it to bid
  still lower.
- Busy sellers, sellers that did not advertise, and sellers with no eligible
  external demand receive no quote feedback. Self-demand does not count.

External eligibility uses the request's AC threshold and excludes the seller's
own authorship. Insufficient budgets can still drive competitive undercutting.
Feedback uses two minimum thresholds from distinct authors, avoiding a complete
seller-by-request scan.

Quotes remain within bounds. A feedback update affects a future offer, never
an accepted contract. Completion rewards and review-effort choices are unchanged.

## Author policy and release

The author request hook still supplies a minimum AC and maximum affordable
ownership share. The effective ceiling is limited by that cap, remaining author
ownership and the existing paper review cap.

In adaptive mode, a paper starts with the author's current starting budget,
initially `market_author_initial_share`. An unmatched request increases its
budget each timestep up to the ceiling. A match lowers the author's starting
budget for subsequent new requests, based on the successful request's budget.
Existing pending papers keep their own state. Simultaneous requests are handled
in the existing shuffled order. Withdrawn and completed requests do not retain
pending-budget state.

In static mode, each request uses its full effective ceiling as before.
The `budget` release policy withholds a paper when its maximum affordable share
is below one price tick; `always` allows requests even with a zero budget.
`request_reviews_enabled=False` and custom `review_market_request` overrides
remain available. This is a configurable release rule, not a learned policy.

## Parameters

All defaults live in `SimConfig` in `config.py`. Shares refer to the whole paper,
not a percentage of the author's remaining stake.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `market_quote_policy` | `adaptive` | `adaptive` or `fixed` seller behaviour |
| `market_default_ask_share` | 0.005 | Initial quote: 0.5% |
| `market_ask_min_share` | 0.0001 | Adaptive ask floor: 0.01% |
| `market_ask_max_share` | 0.05 | Adaptive ask ceiling: 5% |
| `market_ask_increase_ticks` | 1 | Increase after a match |
| `market_ask_decrease_ticks` | 1 | Decrease after eligible unmet demand, excluding own refusals |
| `market_budget_policy` | `adaptive` | `adaptive` or `static` author budgets |
| `market_author_initial_share` | 0.01 | Initial author starting budget: 1% |
| `market_author_max_share` | 0.05 | Default author ceiling: 5% |
| `market_budget_increase_ticks` | 1 | Increase after an unmatched request |
| `market_budget_decrease_ticks` | 1 | Reduction in next starting budget after matching |
| `market_release_policy` | `budget` | `budget` or `always` |
| `market_share_tick` | 0.0001 | One tick is 0.01 percentage points |
| `market_candidate_limit` | 5 | Maximum sampled candidates per request |
| `market_min_reviewer_ac` | 0 | Default minimum public AC |
| `market_ac_bin_edges` | 1,10,100,1000 | Bounded candidate-search index |

Step sizes are nonnegative integers; zero disables that particular adjustment.
Asks round upward and budgets downward to valid ticks. Ask bounds must contain
at least one tick. Invalid policies, nonfinite inputs and inconsistent bounds
fail at environment construction or request/quote validation.

## Running and observing the mechanism

```powershell
python run_simulation.py --market-mechanism sampled_bidding --heuristic-agents 4 --random-agents 4 --rl-agents 0 --dqn-agents 0 --low-talent-rl-agents 0 --probabilistic-agents 0 --timesteps 200 --no-archive
```

One-off overrides use the same field names with hyphens:

```powershell
python run_simulation.py --market-mechanism sampled_bidding --heuristic-agents 4 --random-agents 4 --rl-agents 0 --market-ask-increase-ticks 3 --market-budget-increase-ticks 2 --market-ac-bin-edges 1,10,100,1000 --no-archive
```

The fixed-price control uses `--market-quote-policy fixed
--market-budget-policy static --market-release-policy always` on the same command.
The older comparison and dependency-matrix runners select these fixed controls
explicitly, preserving their experimental meaning.

`history.json` includes `market_quotes`, `market_requests`, `market_trades` and
`market_metadata`. Each quote/request records the timestep, stable ID and actual
share/tick value. Saved run configuration includes the effective CLI overrides.

## Validation

`test_variable_market.py` exercises quote feedback and bounds, configurable step
sizes, fixed controls, waiting-budget growth, next-request budget changes, lack
of external demand, refusals, individual state isolation, locked contracts,
withdrawal cleanup, history round trips and CLI/configuration plumbing.

`validate_variable_market.py` runs fixed and adaptive controls through the normal
simulation builder. The validation uses four heuristic and four random agents,
200 steps, seeds 11/22/33, continuous and discrete modes: 12 cases, 2,400 checked
timesteps plus a seeded replay. Counts, steps, seeds and output directory are
command-line inputs to this test runner.

The initial validation found changing quotes for all eight agents in each
adaptive case and none in fixed controls. For seed 11 in continuous mode,
advertised asks ranged from 0.38% to 0.71%, and author request budgets from 0.92%
to 1.18%. These are observed trajectories, not a claimed equilibrium or benefit.

```powershell
python -m unittest test_variable_market test_review_market test_market_dependencies test_citation_network test_talents test_experience test_fixed_strategy
python validate_variable_market.py --steps 200 --seeds 11,22,33
```

## Limits

This is a simple bounded feedback policy, not optimal bidding, a price-priority
double auction or a guarantee of balanced supply and demand. The AC/ask selection
rule is unchanged; good/bad-faith effort does not determine the ownership share.
Quotes can reach their floor/ceiling. Rate changes or different initial budgets
can change participation, so the new policies require fresh economic comparisons.

RL/DQN, unlimited synthetic training supply, and the separate `--fixed-strategy`
cohort runner have not been adapted to this market. Unsupported combinations
fail explicitly rather than silently running a different mechanism.
