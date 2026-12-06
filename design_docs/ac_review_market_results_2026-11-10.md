# AC-to-price reviewer marketplace: implementation and preliminary evaluation

Date: November 10, 2026. Base: local main `ad5a586`.
Implementation branch: `codex/ac-review-market`. Changes in the previous working directory were preserved.

## Implemented mechanism

Reviewers submit quotes; authors specify a minimum AC and maximum ownership-share payment. The market indexes reviewers by their beginning-of-timestep AC snapshots and samples at most five candidates. After excluding self-review, insufficient AC and over-budget quotes, it ranks candidates by AC divided by quote. The reviewer confirms acceptance before the quote is locked and the existing review workflow begins.

AC guarantees neither review quality nor causal citation contribution. Zero-AC ties are randomized. The first version uses an overridable fixed quoting policy, without forced undercutting or learned quotes.

The first version supports fixed heuristic and random strategies in continuous and discrete review modes. Existing RL/DQN policies lack adapters for the new market; using them in the new mode raises an explicit error. No RL training was performed. Configuration and interfaces are documented in `ac_review_market.md`.

## First establish operational correctness

1. Each agent uses exactly one labour turn per timestep.
2. Papers cannot receive duplicate reviews; agents cannot take duplicate commitments; both sides maintain consistent state.
3. Ownership shares are finite, nonnegative and sum to one; total agent AC equals total paper AC.
4. Quotes respect budgets and available author ownership; subsequent quotes cannot change a locked contract.
5. Each paper has a bounded search per timestep; legacy all-reviewer price tables and all-pairs matching are bypassed.
6. Multi-step execution continues to support writing, publication, reviewing and settlement; a transaction rate is not guaranteed.

All 13 new marketplace tests passed. The 79 legacy tests had the same four failures and one error before and after the changes, with no new regressions. In addition to the four existing failures identified by the project, local main already had an error in `test_subthreshold_review_consumes_opportunity_without_reward`: the default threshold is zero, so the test passes -0.5 effort and triggers nonnegative-input validation. This error was not introduced here. Before/after logs are in `experiments/ac_review_market/`.

## Then assess whether the effects are acceptable

The main comparison uses 32 agents (half heuristic, half random), 1,000 timesteps and five paired seeds: 11/22/33/44/55. Each agent starts with two zero-AC papers. Quotes of 0.25%, 0.5% and 1% are assigned by agent order, independently of initial talent. Equal seeds produce identical initial worlds, but subsequent random action trajectories can differ. Labour, capacity and accounting invariants are checked each timestep.

Five experimental arms:

- Legacy: original formula pricing and allocation.
- Legacy allocation with fixed asks: the same per-reviewer asks as the new market, retaining legacy allocation and participation decisions.
- Sampled market: AC-to-price ranking with at most five candidates per paper per timestep.
- Full candidates: the same new market with all candidates visible, to diagnose bounded-search effects.
- Random ranking: the same new market, quotes and sampling, with randomized selection among eligible candidates, to assess the ranking rule.

The following are five-seed means; they do not establish general or long-run equilibrium.

| Metric | Legacy | Legacy allocation, fixed asks | Sampled market | Random ranking | Full candidates |
| --- | ---: | ---: | ---: | ---: | ---: |
| New papers | 583.8 | 583.0 | 581.2 | 582.0 | 580.0 |
| Completed reviews | 645.4 | 645.0 | 641.6 | 643.6 | 642.4 |
| Writing labour share | 93.78% | 93.77% | 93.02% | 93.56% | 93.62% |
| Good-faith fraction (existing effort classification) | 43.48% | 43.63% | 50.94% | 46.37% | 45.38% |
| Cumulative model-generated review uplift | 83573.6 | 89346.5 | 98075.7 | 91053.5 | 90656.0 |
| Author net benefit, including the share cost of existing AC | 60673.3 | 86808.0 | 96060.7 | 88560.2 | 89132.1 |
| Mean matched-paper wait, timesteps | 0.189 | 0.189 | 0.448 | 0.477 | 0.406 |
| Mean agreed share | 5.324% | 0.574% | 0.418% | 0.575% | 0.316% |
| Assignment Gini | 0.178 | 0.198 | 0.351 | 0.211 | 0.632 |
| Final AC Gini | 0.133 | 0.141 | 0.132 | 0.131 | 0.126 |
| Unmatched papers at end | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

## Interpretations requiring care

Author net benefit uses a same-paper, no-review baseline and deducts ongoing income surrendered through ownership shares and the transferred share of already accumulated AC. It does not include the full counterfactual writing opportunities forgone by authors or reviewers, so it is not total social welfare. Model-generated uplift is not real citation growth. This local-main version uses its own paper accrual model.

The legacy comparison measures the combined mechanism change. Fixed asks with legacy allocation reduce pricing differences, but participation and acceptance logic still differ. Random ranking is a closer control for the AC-to-price rule itself. Paired mean differences and standard errors are stored in the results JSON. Five seeds do not establish general causal improvement.

The results show tradeoffs: evaluate output, model-generated contribution, author net benefit, labour allocation, waiting and assignment concentration together. Assignment concentration and capital concentration are different metrics. Higher total AC or review uplift alone does not establish success.

For the next round, agree in advance on acceptable publication losses, waiting increases and assignment concentration; then test more seeds, quote scales and candidate counts. No quotas, subsidies or automatic balance controllers were added to obtain a favourable evaluation. The observed writing fraction is an economic and strategic outcome, not an established healthy optimum.

A shorter four-arm comparison with 16 agents, 300 timesteps and five seeds is available at `experiments/ac_review_market/results.json` to inspect behaviour at a smaller scale.

## Reproduction

```powershell
python -m unittest test_review_market -v
python compare_review_markets.py --steps 1000 --agents 32 --seeds 11,22,33,44,55 --output experiments/ac_review_market_long
```

Rerunning regenerates all five arms. The production default remains `legacy`; explicitly enable the new market with `--market-mechanism sampled_bidding` for comparison and gradual adoption.
