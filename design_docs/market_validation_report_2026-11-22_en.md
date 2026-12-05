# November 22, 2026 — Reviewer Market Mechanism: Validation Report

**Validation completed:** November 22, 2026

**Uploaded:** December 5, 2026

**Branch:** `codex/ac-review-market`

**Integration baseline:** `c8789bf`, incorporating `agent_testing` through `a615e3e`.

## Purpose and scope

Validate the existing AC-to-price reviewer marketplace after its integration with
the citation-based `agent_testing` branch. The checks cover intended variable
dependencies, agent-state isolation, separation of legacy and sampled markets,
boundary conditions, reproducibility, and supported multi-step simulations.

The mechanism accepts reviewer ownership-share quotes, samples candidates from
AC buckets, ranks eligible candidates by AC divided by their quote, requests
reviewer acceptance, and locks the agreed ownership share. Reviewing uses the
agent's existing labour budget and settlement rules.

Quotes remain fixed strategy inputs in this version. This validation does not
establish adaptive bidding, equilibrium pricing, or a continuous double auction.
No RL training was performed.

## Validation design

| Category | Controlled checks | Outcome |
| --- | --- | --- |
| Ranking dependencies | Change AC or price while holding other ranking inputs fixed; vary talent and review history separately | Ranking follows AC/price; talent and history do not directly enter selection |
| Agent-state isolation | Change one agent's quote, budget and mutable pricing state | Other agents' corresponding state remains unchanged |
| Market separation | Vary legacy pricing controls in sampled mode, and sampled controls in legacy mode | Controlled trajectories remain unchanged by the inactive mechanism's controls |
| Boundaries and failures | Zero budgets, no supply, empty worlds, refusals, invalid inputs, tick rounding and callback exceptions | Valid boundaries execute; invalid inputs fail explicitly; temporary quotes are cleaned up |
| Randomness and sampling | Seed replay, zero-AC ties, unequal bucket populations and market RNG isolation | Replay agrees; no fixed-ID preference or uniform-bucket sampling bias detected |
| Integration and sensitivity | Population, review paradigm, market mode, candidate count, ask scale and initial supply | All 51 specified scenarios complete with per-step invariants satisfied |

These are controlled software-dependency checks, not a proof of statistical
independence between all economic variables. Talent can still affect work speed,
acceptance, production and actual review outcomes. Competition can legitimately
change another agent's opportunities without changing that agent's stored inputs.

## Parameters and scenario matrix

The integration matrix contains 24 scenarios:

- Population: heuristic only, random only, or an equal mix; 12 agents per world.
- Review paradigm: continuous or discrete.
- Market: legacy or sampled bidding.
- Seeds: 11 and 22.
- Duration: 250 timesteps per scenario.
- Initial corpus: two zero-AC papers per agent.
- Initial writing progress: not randomized.

Shared quality/rate talents are enabled using a synthetic paired pattern
`0.8 + 0.1 * (agent_index % 5)` for both values. This is a code-path stress
population, not evidence that quality and speed are statistically independent.
Citation rewards, publication experience and review-quality draws remain enabled.
The active publication mode is threshold with a uniform effort target of 20–20;
actual progress per timestep depends on working speed and experience.

The sampled market's reference settings are:

| Parameter | Reference setting |
| --- | --- |
| Candidate cap | 5 per request per timestep |
| Minimum reviewer AC | 0 |
| Author budget | At most 5% of whole-paper ownership |
| Reviewer asks | Fixed heterogeneous shares: 0.25%, 0.5%, or 1% |
| Price tick | 0.0001 of ownership, or 0.01 percentage points |
| AC bucket boundaries | 1, 10, 100 and 1,000 |

The sensitivity suite adds 27 scenarios: nine configurations, each with seeds
11, 22 and 33. They vary candidate count, ask scale, initial supply, zero author
budget and author withholding. Together, the matrix covers 12,750 timesteps,
plus a separate 250-step reproducibility replay.

## Fixes made during validation

1. **Consistent zero-budget handling.** A global author budget of zero is now
   valid, matching the existing per-author zero-budget behaviour. It produces
   no paid matches rather than a configuration error.
2. **Strict candidate-count validation.** Boolean `True` is no longer accepted
   as integer candidate count 1.
3. **Explicit unsupported-mode rejection.** Combining the sampled market with
   unlimited synthetic training supply now raises a clear construction-time
   error. Synthetic supply authors have not been adapted to this marketplace.

Experiment metadata also records actual scenario seeds, populations, review
paradigms and initialization overrides, rather than misleading module defaults.

## Results

**All 65 focused tests passed:** 22 new dependency tests, 13 existing market
tests, and 30 citation, talent, experience and fixed-strategy tests.

All 51 scenarios passed checks for labour budgets, unique assignments,
consistent review state, no self-review, ownership conservation, finite capital,
capital accounting, candidate-search limits and author budgets. Same-seed replay
reproduced the recorded outcomes.

The complete `test_simulation` suite has 91 tests and 21 failures. Its failure
set matches the saved, unmodified `agent_testing` baseline: **no new regression
failures were detected**. The complete test suite should not be described as green.

### Sensitivity observations

The following are three-seed means for mixed populations in the sampled,
continuous market. Waiting times cover matched papers; pending papers are
reported separately.

| Configuration | New papers | Completed reviews | Writing time | Mean wait | Pending papers |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reference: K=5, two initial papers per agent | 136.00 | 157.33 | 88.93% | 1.522 | 0.00 |
| K=1 | 137.00 | 157.33 | 89.43% | 3.821 | 1.67 |
| K=12 | 136.67 | 157.67 | 89.10% | 1.384 | 0.00 |
| Half asks | 136.00 | 158.00 | 89.06% | 1.532 | 0.00 |
| Double asks | 137.33 | 159.67 | 89.24% | 1.140 | 0.67 |
| No initial papers | 136.00 | 132.33 | 90.34% | 0.355 | 0.33 |
| Ten initial papers per agent | 136.67 | 254.33 | 84.61% | 20.577 | 0.00 |
| Zero author budget | 155.67 | 0 | 100% | No matches | 179.00 |
| Authors withhold papers | 155.67 | 0 | 100% | No matches | 0.00 |

Reducing the candidate cap increased waiting in these runs. Larger initial
inventories increased startup waiting. Zero budgets and withholding prevented
trading while allowing writing to continue. Ask reductions are rounded upward
to price ticks, so effective transaction prices are not always exactly halved.

These short, three-seed comparisons are descriptive. They do not establish an
optimal candidate count, price, labour allocation or long-run equilibrium.

## Important variable and metric distinctions

- **AC:** accumulated citation/portfolio capital, used as an observable selection
  signal; it is not cash deducted to buy a review or verified reviewer expertise.
- **Price:** a fraction of whole-paper ownership. A quote of 0.005 means 0.5%.
- **Effort versus time:** working-speed draws and experience affect effort per
  timestep. A three-unit good-faith threshold is not necessarily three days.
- **Locked share:** later quote changes cannot modify an accepted contract.
- **Waiting:** first-request waiting and first-listing waiting can differ after
  withdrawal; matched and unmatched waiting must not be conflated.
- **Total AC:** the citation model distributes a fixed budget per new paper when
  eligible citation targets exist. Reviewing changes allocation weights rather
  than directly expanding that budget. Total AC alone is not a review-value metric.

The historical accrual-difference metric from the older main-based pilot must
not be interpreted as realized citation gains on the integrated baseline.

## Conclusions and remaining limits

The tested fixed-strategy configurations execute consistently, the intended
ranking dependencies are preserved, and the validation detected no additional
legacy regressions. The identified configuration boundaries have been repaired.

This does not guarantee success for every possible parameter combination.
Some legacy scenarios produce no reviews under their economic settings; no
trade can be an expected outcome. Dynamic quotes, new-market RL/DQN adapters
and unlimited synthetic training supply remain outside this implementation.

The simulator also uses process-global paper and agent lists. Sequential world
reconstruction is tested; interleaving independent worlds in one process is not
an isolation guarantee. Parallel experiments should use separate processes.

Further mechanism evaluation should compare publication throughput, author and
reviewer net benefits, citation allocation, waiting and concentration against
explicit controls. Successful execution alone does not prove economic improvement.

## Reproduction and supporting files

```powershell
python -m unittest test_market_dependencies test_review_market test_citation_network test_talents test_experience test_fixed_strategy -v
python -m unittest test_simulation
python validate_market_dependencies.py
```

- Detailed variable ledger: `design_docs/market_dependency_validation_2026-12-05.md`.
- Raw validation artifacts: `experiments/market_dependency_validation_2026-12-05/`.
- Scenario runner: `validate_market_dependencies.py`.
- Dependency tests: `test_market_dependencies.py`.

The report dates above follow the requested project timeline. Raw artifact paths
and logs retain their original recorded dates and are preserved without alteration.
