# AC-to-price marketplace: single-run simulation results

This run is complete; no RL training was performed. Script: `run.py`; raw data: `history.json`; summary: `summary.json`; execution log: `run.log`.

## Settings

- 20 heuristic and 20 random agents, continuous review, 1,000 timesteps, seed 11.
- Standard `build_simulation()` initialization: ten initial papers per agent, 400 in total.
- Candidate limit five, minimum AC zero, author budget at most 5% of whole-paper ownership.
- All reviewers quote a fixed 0.5% share. Ranking therefore reduces to candidate AC; this run cannot validate heterogeneous-quote price competition or equilibrium prices.
- Other parameters use this branch's current `SimConfig` defaults; the full configuration is recorded in the summary file.

## Operational correctness

Checks passed in all 1,000 timesteps: one labour turn per agent, consistent review states, no duplicate allocation or self-review, finite nonnegative ownership summing to one, consistent capital accounting and bounded candidate search.

| Metric | Result |
| --- | ---: |
| New papers | 703 |
| Final papers, including initial inventory | 1103 |
| Completed reviews | 1101 |
| Active reviews at end | 2 |
| Papers waiting for matching at end | 0 |
| Writing labour share | 90.54% |
| Reviewing labour share | 9.46% |
| Good-faith reviews | 564 (51.23%) |
| Bad-faith reviews | 537 (48.77%) |

Writing and reviewing continued, with no observed collective shift to reviewing or persistent marketplace backlog. This does not establish that 90.54% is optimal or universally healthy.

## Separate startup inventory from new papers when measuring waits

Mean waiting time across all matches was 8.61 timesteps; the 95th percentile was 42. This largely reflects 400 initial papers entering simultaneously, and must not be interpreted as each new paper waiting 8.61 steps during normal operation.

| Paper cohort | Matches | Mean wait | Maximum wait |
| --- | ---: | ---: | ---: |
| Initial papers | 400 | 23.723 steps | 49 steps |
| New papers | 703 | 0.013 steps | 1 step |
| Matches in final 200 steps | 147 | 0.007 steps | 1 step |

In the final 200 steps, writing accounted for 93.21% of labour, 149 reviews completed, and the good-faith fraction was 57.05%. The 147 matches and 149 completions differ because some reviews were claimed before this window.

## Strategy-group outcomes

| Metric | Heuristic agents | Random agents |
| --- | ---: | ---: |
| New papers, excluding 200 initial papers per group | 340 | 363 |
| Completed reviews | 428 | 673 |
| Good-faith fraction | 89.02% | 27.19% |
| Mean completed-review effort | 5.62 | 2.04 |
| Mean final AC | 23,229.14 | 23,441.84 |

Heuristic agents reviewed more diligently but finished with approximately 0.91% lower mean AC. Random agents completed more short reviews and published more papers. This run does not support the claim that more diligent reviewing automatically produces more capital, nor establish random-strategy superiority across seeds.

Final AC attributable to reviewer holdings across both groups was approximately 4667.07, or 0.50% of total AC of 933419.52. Under these settings, final capital mainly reflects writing and initial-paper holdings. Selecting by AC therefore does not select a pure review-contribution indicator.

## Concentration and supported conclusions

Assignment Gini was 0.292; the busiest 20% of agents received 36.63% of assignments. Final capital Gini was 0.163. Assignment and capital concentration are different. Without a legacy-market control under the same settings, these absolute values do not establish whether inequality increased or decreased.

Supported: the mechanism runs, accounting and time budgets remain intact, and new papers find reviewers quickly. Not established: that AC selection outperforms alternatives or incentivizes more good-faith reviewing. One seed and identical quotes cannot establish price competition, long-run equilibrium or real citation benefits.

The most useful next validation is to retain initialization and work strategies, introduce explicit quote differences, and compare AC-to-price ranking against random ranking under the same workflow. Evaluate review-generated benefit, author net benefit, publication, waiting and assignment concentration together rather than final AC alone.

## Reproduction

```powershell
python experiments/ac_market_single_2026-11-10/run.py
```

This overwrites the run outputs in this directory without publishing to the gallery or changing global configuration defaults.
