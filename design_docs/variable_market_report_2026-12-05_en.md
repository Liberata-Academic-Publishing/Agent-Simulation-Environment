# December 5, 2026 — Variable Reviewer Quotes and Author Budgets

Completed and uploaded on December 5, 2026.

Branch `codex/ac-review-market`, based on the integrated `agent_testing` history.
This report follows the November 22 validation report and covers the next
implementation step: replacing repeated fixed quotes and budgets with adjustable
market behaviour.

## Purpose

The previous implementation accepted reviewer quotes but normally submitted the
same 0.5% share every time. Authors also reused a fixed budget. The matching
workflow worked, but it did not show how prices or budgets changed with market
outcomes.

This update gives each reviewer a quote state and each pending paper a budget
state. The matching rule remains AC divided by the requested ownership share.
Agents still choose whether to accept a review and use their existing labour
budget to complete it.

## What changed

| Previously | Now |
| --- | --- |
| A reviewer repeatedly submitted its initial quote | Its next quote can increase after a match or decrease after an unfilled offer |
| An author repeatedly used its full ownership-share ceiling | A request starts with a separate budget and can increase it while waiting |
| Paper release used the default request behaviour | A configurable budget rule or the existing author hook controls release |
| Most market settings required editing configuration | Every market setting can also be overridden from the command line |
| History primarily recorded completed matches | Advertised quotes, request budgets and the full market configuration are also recorded |

Candidate count, minimum reviewer AC, AC buckets and tick size were already
configuration variables. They remain configurable. Basic constraints such as
ownership summing to one and one active review per agent remain invariants.

## Reviewer quoting policy

In adaptive mode, a reviewer starts from its configured initial quote. A match
raises its next quote by the configured number of price ticks. An unfilled offer
lowers its next quote when there was eligible demand from another author.

A reviewer that rejects an invitation keeps its quote unless it later matches
another paper. Rejecting an inadequate return should not force the reviewer to
offer the same work for even less. Busy reviewers, reviewers that did not
advertise, and reviewers with no eligible external demand receive no feedback.

Quotes stay within their configured limits. Later quote changes never alter the
ownership share in an existing contract. Fixed quoting remains available as a
control.

## Author budget and paper release

An adaptive request starts with the author's current starting budget, initially
1% of the whole paper. If the paper remains unmatched, its budget increases by
the configured number of ticks. The budget cannot exceed the author's cap,
remaining ownership or the paper's review-share limit.

A match lowers the author's starting budget for subsequent new requests.
Existing pending papers keep their own budgets. Withdrawn or completed requests
do not retain pending-budget state.

The budget release policy withholds a paper if its maximum affordable share is
below one tick. The alternative `always` policy allows a request even with a zero
budget. Authors can still withhold papers through their request hook. This is a
configurable rule, not a learned paper-release strategy.

## Parameters

Defaults live in `config.py`. Ownership shares refer to the whole paper.

| Parameter | Default |
| --- | --- |
| Seller quote policy | Adaptive |
| Initial reviewer quote | 0.5% |
| Reviewer quote floor / ceiling | 0.01% / 5% |
| Quote increase after a match | 1 tick |
| Quote decrease after an eligible unfilled offer | 1 tick |
| Author budget policy | Adaptive |
| Initial author budget | 1% |
| Author budget ceiling | 5% |
| Budget increase while waiting | 1 tick |
| Reduction in the next starting budget after a match | 1 tick |
| Paper release policy | Budget |
| Price tick | 0.01 percentage points |
| Candidate limit | 5 per request per timestep |
| Minimum reviewer AC | 0 |
| AC bucket boundaries | 1, 10, 100 and 1,000 |

Adjustment sizes and limits are configurable. A zero adjustment size disables
that adjustment. Initial conditions remain parameters; they are not eliminated
by making later behaviour adaptive.

Legacy remains the default market. These policies apply when `sampled_bidding`
is selected. The older comparison runners explicitly retain fixed quotes and
static budgets so that their controls do not silently change.

## Validation setup

The simulation checks used four heuristic and four random agents, 200 timesteps
per run, seeds 11, 22 and 33, and both continuous and discrete review modes.
Each setting was run with fixed controls and adaptive policies, giving 12 cases
and 2,400 checked timesteps. An additional seeded replay compared the full
quote, request and trade trajectories.

The normal command-line entry point was also checked with non-default quote and
budget adjustment sizes. Saved history correctly recorded the supplied values.

## Results

| Check | Result |
| --- | ---: |
| New variable-policy tests | 18 |
| Focused tests passed | 83 |
| Simulation cases completed | 12 |
| Checked timesteps | 2,400 |
| Same-seed replay | Passed |
| Fixed-control quotes | Unchanged |
| Adaptive reviewers with changing quotes | All eight in each adaptive run |
| Full simulation suite | 21 failures in 91 tests |
| Additional failures against the saved baseline | 0 |

Tests cover quote adjustments and limits, budget growth, future-request budgets,
refusals, lack of external demand, agent-state isolation, locked contracts,
withdrawal cleanup, invalid settings, history round trips and CLI configuration.
The full suite retains the same baseline failures and is not fully green.

For seed 11, the observed trajectories were:

| Review mode | Policy | Reviewer quote range | Request budget range |
| --- | --- | ---: | ---: |
| Continuous | Fixed | 0.50% | 5.00% |
| Continuous | Adaptive | 0.38%–0.71% | 0.92%–1.18% |
| Discrete | Fixed | 0.50% | 5.00% |
| Discrete | Adaptive | 0.34%–0.61% | 0.94%–1.06% |

These observations confirm that quotes and budgets now change during complete
simulations. They do not establish that adaptive policies improve welfare,
review quality or market stability.

## Conclusions and remaining work

The market now supports variable prices and budgets rather than repeatedly
using the same values. Configuration, command-line overrides and saved history
expose the policy inputs and actual trajectories.

This is a bounded feedback policy. It is not optimal bidding or a continuous
double auction. Quotes can reach their limits, and different adjustment sizes
can change participation. Further comparisons should assess author and reviewer
net benefits, publication throughput, citation allocation, waiting and
concentration together.

RL/DQN adapters, unlimited synthetic training supply and the separate
`--fixed-strategy` cohort runner remain unsupported for the sampled market.
The new behaviour does not change good/bad-faith classification or contract
settlement rules.

## Implementation and source record

- Implementation guide `design_docs/variable_market.md`.
- Policy tests `test_variable_market.py`.
- Simulation runner `validate_variable_market.py`.
- Results and logs `experiments/variable_market_validation/`.
- Existing pull request [#28](https://github.com/Liberata-Academic-Publishing/Agent-Simulation-Environment/pull/28), targeting `agent_testing`.

```powershell
python -m unittest test_variable_market test_review_market test_market_dependencies test_citation_network test_talents test_experience test_fixed_strategy
python validate_variable_market.py --steps 200 --seeds 11,22,33
```
