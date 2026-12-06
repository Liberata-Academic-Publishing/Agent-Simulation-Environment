"""Reproducible fixed-strategy matrix and sensitivity checks; no RL or archive.

Reports observed outcomes without assuming that more trades or AC are better.
Uses citation-based accounting, not the historical accrual-difference metric.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import random
import statistics

from Agent import Agent
from config import SIM
from Environment import Environment
from HeuristicAgent import HeuristicAgent
from History import History, gini
from Paper import Paper
from RandomAgent import RandomAgent


def run_case(label, seed=11, population='mixed', paradigm='continuous',
             mechanism='sampled_bidding', steps=250, initial=2, candidates=5,
             ask_scale=1, budget=.05, participation=.5, release=True):
    random.seed(seed)
    Agent.all_papers, Agent.all_agents, Agent.training_supply_holdings = [], [], []
    agents = []
    for i in range(12):
        cls = HeuristicAgent if population == 'heuristic' or (population == 'mixed' and i % 2 == 0) else RandomAgent
        a = cls(1, name=f'agent_{i}')
        a.configure_talents(.8 + .1*(i % 5), .8 + .1*(i % 5))
        a.review_ask = (.0025, .005, .01)[i % 3]*ask_scale
        a.request_reviews_enabled = release
        if isinstance(a, RandomAgent):
            a.claim_probability = participation
        agents.append(a)
    papers = [Paper(a, quality=1, current_ac=0, market_listed=True) for a in agents for _ in range(initial)]
    for p in papers:
        p.list_on_market(0)
    Agent.all_papers = papers
    config = replace(SIM, market_candidate_limit=candidates, market_author_max_share=budget,
        market_quote_policy='fixed', market_budget_policy='static', market_release_policy='always')
    history = History(track_papers=False)
    env = Environment(agents=agents, papers=papers, history=history,
        review_paradigm=paradigm, market_mechanism=mechanism, market_config=config,
        market_seed=seed, randomize_initial_paper_progress=False)
    initial_count = len(papers)
    for _ in range(steps):
        before = len(history.actions)
        env.run_timestep()
        turns = history.actions[before:]
        labour = Counter(label for _,label,kind,_ in turns if kind != 'review_finished_peer_review')
        require(len(labour) == len(agents) and all(n == 1 for n in labour.values()), 'labour count')
        busy = [a.active_review_paper for a in agents if a.active_review_paper is not None]
        require(len(busy) == len(set(busy)), 'duplicate assignment')
        for a in agents:
            require(math.isfinite(a.academic_capital) and a.academic_capital >= 0, 'invalid AC')
            if a.active_review_paper is not None:
                require(a.active_review_paper.review_in_progress_by is a, 'review state mismatch')
        for p in env.papers:
            require(all(math.isfinite(s) and 0 <= s <= 1 for s in p.share_distribution.values()), 'invalid ownership')
            require(math.isclose(sum(p.share_distribution.values()), 1, abs_tol=1e-9), 'ownership conservation')
            require(len(p.review_records) <= 1 and p.reviewer is not p.author, 'invalid review')
        require(math.isclose(sum(a.academic_capital for a in agents), sum(p.current_ac for p in env.papers),
                             rel_tol=1e-9, abs_tol=1e-8), 'capital conservation')
        if env.review_market is not None:
            m = env.review_market
            require(m.metrics['candidates'] <= candidates*m.metrics['requests'], 'candidate bound')
            for trade in m.trades:
                require(0 < trade.agreed_share <= budget + 1e-12, 'author budget')
                require(trade.author_id != trade.reviewer_id, 'self review')
    done = history.completed_reviews
    counts = Counter(kind for _,_,kind,_ in history.actions)
    writing = counts['write_paper'] + counts['review_finished_write']
    claims = [p for p in env.papers if p.review_claimed]
    allocations = Counter(agents.index(p.reviewer or p.review_in_progress_by) for p in claims)
    return dict(label=label, seed=seed, population=population, paradigm=paradigm,
        mechanism=mechanism, steps=steps, initial_papers=initial_count, candidates=candidates,
        ask_scale=ask_scale, budget=budget, release=release, participation=participation,
        initial_progress_randomized=False, shared_talents=True,
        reviewer_asks=[a.review_ask for a in agents],
        agent_talents=[dict(quality=a.quality_talent, rate=a.rate_talent) for a in agents],
        config=effective_config(asdict(config), seed, population, paradigm, mechanism, steps, initial),
        new_papers=len(env.papers)-initial_count, completed_reviews=len(done),
        good_faith_fraction=sum(r[4]=='good_faith' for r in done)/len(done) if done else None,
        writing_fraction=writing/(steps*len(agents)),
        total_ac=sum(a.academic_capital for a in agents),
        capital_gini=gini(a.academic_capital for a in agents),
        assignment_gini=gini(allocations.get(i,0) for i in range(len(agents))),
        pending=sum(p.review_available for p in env.papers),
        mean_wait=statistics.mean(p.time_on_market_timesteps for p in claims) if claims else None,
        mean_share=statistics.mean(p.agreed_review_share for p in claims) if claims else None,
        invariant_steps_passed=steps, healthy_execution=True)


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def effective_config(config, seed, population, paradigm, mechanism, steps, initial):
    """Record scenario overrides rather than misleading module-default counts."""
    heuristics = 12 if population == 'heuristic' else 6 if population == 'mixed' else 0
    return dict(config, seed=seed, review_paradigm=paradigm, market_mechanism=mechanism,
        num_timesteps=steps, num_heuristic_agents=heuristics, num_random_agents=12-heuristics,
        num_rl_agents=0, num_dqn_agents=0, num_low_talent_rl_agents=0, num_probabilistic_agents=0,
        init_papers_per_agent=initial, init_ac_min=0, init_ac_max=0,
        randomize_initial_paper_progress=False)


def main():
    out = Path('experiments/market_dependency_validation_2026-12-05')
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    cases = []
    for population in ('heuristic', 'random', 'mixed'):
        for paradigm in ('continuous', 'discrete'):
            for mechanism in ('legacy', 'sampled_bidding'):
                for seed in (11,22):
                    cases.append(dict(label='integration', population=population,
                        paradigm=paradigm, mechanism=mechanism, seed=seed))
    variants = dict(reference={}, candidates_1=dict(candidates=1),
        candidates_12=dict(candidates=12), ask_half=dict(ask_scale=.5),
        ask_double=dict(ask_scale=2), initial_0=dict(initial=0), initial_10=dict(initial=10),
        zero_budget=dict(budget=0), no_release=dict(release=False))
    for label, options in variants.items():
        for seed in (11,22,33):
            cases.append(dict(label=label, seed=seed, **options))
    for i, case in enumerate(cases,1):
        row = run_case(**case)
        rows.append(row)
        (out/'results.json').write_text(json.dumps(dict(rows=rows),indent=2),encoding='utf-8')
        print(f'{i}/{len(cases)} {case}: publications={row["new_papers"]} reviews={row["completed_reviews"]} checks=passed',flush=True)
    # Sequential replay must reproduce outcomes, not machine-dependent timings.
    replay = run_case(label='reference', seed=11)
    reference = next(r for r in rows if r['label']=='reference' and r['seed']==11)
    require(replay == reference, 'same-seed replay')
    summary = dict(cases=len(rows), total_steps=sum(r['steps'] for r in rows),
                   sequential_seed_replay='passed', supported_modes='passed',
                   note='No-trade for zero budget or withholding is expected, not a failure.')
    means = {}
    for label in variants:
        group = [r for r in rows if r['label']==label]
        means[label] = {key: statistics.mean(r[key] for r in group if r[key] is not None)
                        if any(r[key] is not None for r in group) else None for key in (
            'new_papers','completed_reviews','writing_fraction','total_ac','capital_gini',
            'assignment_gini','pending','mean_wait','mean_share')}
    summary['sensitivity_means'] = means
    (out/'results.json').write_text(json.dumps(dict(summary=summary,rows=rows),indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2),flush=True)


if __name__ == '__main__':
    main()
