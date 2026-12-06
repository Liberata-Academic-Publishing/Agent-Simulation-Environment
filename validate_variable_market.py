"""Compare adaptive and fixed policies through the normal simulation builder."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
import math
from pathlib import Path

from History import History
from config import SIM
from run_simulation import build_simulation


def run_case(steps, seed, heuristics, random_agents, paradigm, adaptive):
    config = replace(SIM, market_quote_policy='adaptive' if adaptive else 'fixed',
                     market_budget_policy='adaptive' if adaptive else 'static',
                     market_release_policy='budget' if adaptive else 'always')
    h = History(metrics={}, track_agents=False, track_papers=False)
    env = build_simulation(h, num_agents=heuristics, random_agents=random_agents,
        rl_agents=0, low_talent_rl_agents=0, dqn_agents=0, probabilistic_agents=0,
        review_paradigm=paradigm, market_mechanism='sampled_bidding',
        market_config=config, seed=seed)
    initial = len(env.papers)
    for _ in range(steps):
        before = len(h.actions)
        env.run_timestep()
        require(len(h.actions)-before == len(env.agents), 'labour budget')
        busy = [a.active_review_paper for a in env.agents if a.active_review_paper is not None]
        require(len(busy)==len(set(busy)), 'duplicate assignment')
        for p in env.papers:
            require(math.isclose(sum(p.share_distribution.values()),1,abs_tol=1e-9), 'ownership conservation')
            require(all(math.isfinite(v) and 0 <= v <= 1 for v in p.share_distribution.values()), 'invalid share')
        require(math.isclose(sum(a.academic_capital for a in env.agents),
                            sum(p.current_ac for p in env.papers),rel_tol=1e-9,abs_tol=1e-8), 'AC accounting')
    seller_values = {}
    for q in h.market_quotes:
        seller_values.setdefault(q['reviewer_id'],set()).add(q['ask_ticks'])
    paper_values = {}
    for r in h.market_requests:
        paper_values.setdefault(r['paper_id'],set()).add(r['budget_ticks'])
    quote_values = sorted({q['ask_share'] for q in h.market_quotes})
    budgets = sorted({r['budget_share'] for r in h.market_requests})
    return dict(seed=seed, steps=steps, paradigm=paradigm,
        heuristic_agents=heuristics, random_agents=random_agents, adaptive=adaptive,
        new_papers=len(env.papers)-initial, completed_reviews=len(h.completed_reviews),
        matches=len(h.market_trades), pending=sum(p.review_available for p in env.papers),
        quote_range=[min(quote_values),max(quote_values)] if quote_values else [],
        budget_range=[min(budgets),max(budgets)] if budgets else [],
        sellers_with_changing_quotes=sum(len(v)>1 for v in seller_values.values()),
        requests_with_changing_budgets=sum(len(v)>1 for v in paper_values.values()),
        checked_timesteps=steps, config={**asdict(config), 'seed':seed,
            'review_paradigm':paradigm,'market_mechanism':'sampled_bidding',
            'num_heuristic_agents':heuristics,'num_random_agents':random_agents,
            'num_rl_agents':0,'num_dqn_agents':0,'num_low_talent_rl_agents':0,
            'num_probabilistic_agents':0,'num_timesteps':steps},
        market_quotes=h.market_quotes,market_requests=h.market_requests,
        market_trades=h.market_trades)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--steps',type=int,default=200)
    parser.add_argument('--heuristics',type=int,default=4)
    parser.add_argument('--random-agents',type=int,default=4)
    parser.add_argument('--seeds',default='11,22,33')
    parser.add_argument('--output',default='experiments/variable_market_validation')
    args = parser.parse_args()
    if args.steps < 1 or min(args.heuristics,args.random_agents) < 0 or args.heuristics+args.random_agents < 2:
        parser.error('positive steps and at least two agents required')
    output = Path(args.output)
    output.mkdir(parents=True,exist_ok=True)
    rows = []
    for seed in map(int,args.seeds.split(',')):
        for paradigm in ('continuous','discrete'):
            for adaptive in (False,True):
                row = run_case(args.steps,seed,args.heuristics,args.random_agents,paradigm,adaptive)
                rows.append(row)
                print({k:v for k,v in row.items() if k not in {'config','market_quotes','market_requests','market_trades'}},flush=True)
                (output/'results.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    # Replay compares the full quote/request/trade trajectories after JSON normalization.
    previous = next(r for r in rows if r['adaptive'])
    replay = run_case(args.steps,previous['seed'],args.heuristics,args.random_agents,
                      previous['paradigm'],True)
    require(json.loads(json.dumps(replay)) == json.loads(json.dumps(previous)), 'seed replay')
    require(any(r['sellers_with_changing_quotes'] for r in rows if r['adaptive']), 'no observed quote adaptation')
    require(all(r['sellers_with_changing_quotes']==0 for r in rows if not r['adaptive']), 'fixed policy changed')
    (output/'summary.json').write_text(json.dumps(dict(cases=len(rows),seed_replay='passed',
        checked_timesteps=sum(r['steps'] for r in rows),adaptive_quotes_observed=True,
        fixed_control_stable=True),indent=2),encoding='utf-8')


if __name__ == '__main__':
    main()
