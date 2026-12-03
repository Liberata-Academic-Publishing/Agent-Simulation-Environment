"""Train and evaluate the four-feature discrete RL agent (FourFeatureRLAgent).

Self-play like ``train_discrete_rl.py``: the RL agents share one tabular Q-table
and learn write / bad-faith claim / good-faith claim in the discrete market.
The state is only paper progress, best offered share, reputation and best paper
quality, bucketed by the ``rl4_*`` settings in config.py.

Two differences from train_discrete_rl.py, so training matches a full run:

* talents are spread over [talent_min, talent_max] as run_simulation.py does
  (and rate talents assigned when ``use_rate_talents`` is on), so the agent
  sees the range of paper quality it meets later;
* the global random seed is set each episode, so training is reproducible.

Outputs: the policy goes to policies/policy_tabular_four_feature.pkl; the
training log and chart go to <output-dir>/four_feature_training_log.json and
four_feature_episode_return.png (default output dir: runs/). Bucket-use reports
for training and for the greedy evaluation print at the end; use them to tune
the rl4_* ranges. Archives to the gallery only when --name is given.

Usage:
    python train_four_feature_rl.py
    python train_four_feature_rl.py --episodes 300 --num-rl 20
    python train_four_feature_rl.py --load policies/policy_tabular_four_feature.pkl --episodes 0
"""

from __future__ import annotations

import argparse
import json
import os
import random
from typing import Any

from Agent import Agent, assign_rate_talents
from config import SIM, TRAIN_DISCRETE
from FourFeatureRLAgent import (
    FeatureStats,
    FourFeatureEnvironment,
    FourFeatureRLAgent,
    FourFeatureTabularQ,
    default_four_feature_policy_path,
)
from HeuristicAgent import HeuristicAgent
from History import History
from Paper import BAD_FAITH_REVIEW, GOOD_FAITH_REVIEW, REVIEW_PARADIGM_DISCRETE
from train_discrete_rl import mean_capital, mean_review_effort, seed_initial_papers

RL_GROUP = FourFeatureRLAgent.__name__


def spread_talent(index: int, count: int) -> float:
    """Talent for agent ``index`` of ``count``, spread as run_simulation.py does."""
    if count <= 1:
        return SIM.talent_min
    return SIM.talent_min + index / (count - 1) * (SIM.talent_max - SIM.talent_min)


def build_env(
    *,
    backend: FourFeatureTabularQ,
    epsilon: float,
    learning: bool,
    num_rl: int,
    num_heuristic: int,
    horizon: int,
    seed: int,
    gamma: float,
    history: History | None = None,
) -> tuple[FourFeatureEnvironment, list[FourFeatureRLAgent], list[HeuristicAgent]]:
    random.seed(seed)
    rng = random.Random(seed)
    Agent.all_papers = []

    rl_agents = [
        FourFeatureRLAgent(
            intrinsic_talent=spread_talent(i, num_rl),
            forecast_horizon_timesteps=horizon,
            name=f"Four-feature RL {i}",
            backend=backend,
            epsilon=epsilon,
            learning=learning,
            gamma=gamma,
        )
        for i in range(num_rl)
    ]
    heuristics = [
        HeuristicAgent(
            intrinsic_talent=spread_talent(i, num_heuristic),
            forecast_horizon_timesteps=horizon,
            name=f"Heuristic {i}",
        )
        for i in range(num_heuristic)
    ]
    agents: list[Agent] = [*rl_agents, *heuristics]
    if SIM.use_rate_talents:
        assign_rate_talents(agents, rng)

    seed_initial_papers(agents, rng)
    env = FourFeatureEnvironment(
        agents=agents,
        papers=Agent.all_papers,
        forecast_horizon_timesteps=horizon,
        review_paradigm=REVIEW_PARADIGM_DISCRETE,
        history=history,
    )
    return env, rl_agents, heuristics


def rl_review_counts(history: History) -> tuple[int, int]:
    """Good- and bad-faith reviews completed by four-feature RL agents."""
    good = bad = 0
    for _, agent_label, _, _, kind in history.completed_reviews:
        if history.agent_groups.get(agent_label) != RL_GROUP:
            continue
        if kind == GOOD_FAITH_REVIEW:
            good += 1
        elif kind == BAD_FAITH_REVIEW:
            bad += 1
    return good, bad


def good_faith_share(good: int, bad: int) -> str:
    return f"{good / (good + bad):.1%}" if good + bad else "n/a"


def build_train_config(args) -> dict[str, Any]:
    return {
        "agent": RL_GROUP,
        "backend": "tabular",
        "features": ["paper_progress", "offered_share", "reputation", "paper_quality"],
        "buckets": SIM.rl4_buckets,
        "reputation_buckets": SIM.rl4_reputation_buckets,
        "share_range": [SIM.rl4_share_min, SIM.rl4_share_max],
        "reputation_range": [SIM.rl4_reputation_min, SIM.rl4_reputation_max],
        "quality_range": [SIM.rl4_quality_min, SIM.rl4_quality_max],
        "episodes": args.episodes,
        "timesteps": args.timesteps,
        "num_rl": args.num_rl,
        "num_heuristic": args.num_heuristic,
        "horizon": args.horizon,
        "review_paradigm": REVIEW_PARADIGM_DISCRETE,
        "review_consideration_probability": SIM.review_consideration_probability,
        "alpha": args.alpha,
        "gamma": args.gamma,
        "eps_start": args.eps_start,
        "eps_end": args.eps_end,
        "seed": args.seed,
    }


def save_training_outputs(training_log: list[dict[str, Any]], output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    log_path = os.path.join(output_dir, "four_feature_training_log.json")
    with open(log_path, "w", encoding="utf-8") as fh:
        json.dump(training_log, fh, indent=2)
    print(f"\nWrote training log to {log_path}")

    try:
        import visualize
    except ImportError as exc:
        print(f"Skipping training chart ({exc}).")
        return
    png_path = os.path.join(output_dir, "four_feature_episode_return.png")
    visualize.plot_episode_return(
        [row["episode"] for row in training_log],
        [row["mean_return"] for row in training_log],
        [row["epsilon"] for row in training_log],
        png_path,
    )
    print(f"Wrote episode return chart to {png_path}")


def train(args) -> None:
    backend = FourFeatureTabularQ(alpha=args.alpha)
    if args.load:
        backend.load(args.load)
        print(f"Loaded four-feature policy from {args.load}")
    elif args.episodes == 0:
        print("Warning: --episodes 0 with no --load evaluates an empty policy.")

    training_stats = FeatureStats(backend.spec)
    FourFeatureRLAgent.stats = training_stats
    training_log: list[dict[str, Any]] = []
    if args.episodes:
        print(
            f"Training four-feature RL: episodes={args.episodes} "
            f"timesteps={args.timesteps} rl={args.num_rl} "
            f"heuristic={args.num_heuristic} buckets={SIM.rl4_buckets} "
            f"reputation_buckets={SIM.rl4_reputation_buckets}"
        )
    for episode in range(args.episodes):
        frac = episode / max(1, args.episodes - 1)
        epsilon = args.eps_start + frac * (args.eps_end - args.eps_start)

        history = History()
        env, rl_agents, _ = build_env(
            backend=backend,
            epsilon=epsilon,
            learning=True,
            num_rl=args.num_rl,
            num_heuristic=args.num_heuristic,
            horizon=args.horizon,
            seed=args.seed + episode,
            gamma=args.gamma,
            history=history,
        )
        env.run(args.timesteps)
        for agent in rl_agents:
            agent.end_episode()

        good, bad = rl_review_counts(history)
        mean_return = mean_capital(rl_agents)
        training_log.append({
            "episode": episode,
            "mean_return": mean_return,
            "mean_review_effort": mean_review_effort(history),
            "epsilon": epsilon,
            "rl_good_faith_reviews": good,
            "rl_bad_faith_reviews": bad,
        })

        last = episode == args.episodes - 1
        if episode % max(1, args.episodes // 10) == 0 or last:
            print(
                f"  ep {episode:4d}  eps={epsilon:.3f}  RL mean AC={mean_return:8.2f}"
                f"  RL good-faith share={good_faith_share(good, bad)}"
            )

    if training_log:
        save_training_outputs(training_log, args.output_dir)

    if args.episodes and not args.no_save:
        save_path = args.save or default_four_feature_policy_path()
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        backend.save(save_path)
        print(f"Saved four-feature policy to {save_path}")

    if training_log and args.name is not None and not args.no_archive:
        from export_run import export_training_run

        run_id = export_training_run(
            training_log, config=build_train_config(args), title=args.name
        )
        print(f"Archived training run to docs/data/{run_id}/ (visible in the gallery).")

    if args.episodes:
        print(training_stats.report("Bucket use during training"))
    evaluate(backend, args)


def evaluate(backend: FourFeatureTabularQ, args) -> None:
    eval_stats = FeatureStats(backend.spec)
    FourFeatureRLAgent.stats = eval_stats
    history = History()
    env, rl_agents, heuristics = build_env(
        backend=backend,
        epsilon=0.0,
        learning=False,
        num_rl=args.num_rl,
        num_heuristic=args.num_heuristic,
        horizon=args.horizon,
        seed=args.seed + 10_000,
        gamma=args.gamma,
        history=history,
    )
    env.run(args.timesteps)
    FourFeatureRLAgent.stats = None

    good, bad = rl_review_counts(history)
    rl_ac = mean_capital(rl_agents)
    print("\nEvaluation (greedy four-feature RL):")
    print(f"  RL mean AC         = {rl_ac:8.2f}")
    print(f"  RL reviews         = {good} good faith, {bad} bad faith "
          f"(good-faith share {good_faith_share(good, bad)})")
    if heuristics:
        heur_ac = mean_capital(heuristics)
        print(f"  Heuristic mean AC  = {heur_ac:8.2f}")
        if heur_ac:
            print(f"  RL / Heuristic     = {rl_ac / heur_ac:6.2%}")
    print(eval_stats.report("Bucket use in greedy evaluation"))


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Train the four-feature discrete Q-learning agent."
    )
    p.add_argument("--episodes", type=int, default=TRAIN_DISCRETE.episodes)
    p.add_argument("--timesteps", type=int, default=TRAIN_DISCRETE.timesteps)
    p.add_argument("--num-rl", dest="num_rl", type=int, default=TRAIN_DISCRETE.num_rl)
    p.add_argument(
        "--num-heuristic", dest="num_heuristic", type=int,
        default=TRAIN_DISCRETE.num_heuristic,
    )
    p.add_argument("--horizon", type=int, default=SIM.forecast_horizon_timesteps)
    p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument("--gamma", type=float, default=SIM.rl_gamma)
    p.add_argument("--eps-start", dest="eps_start", type=float,
                   default=TRAIN_DISCRETE.eps_start)
    p.add_argument("--eps-end", dest="eps_end", type=float,
                   default=TRAIN_DISCRETE.eps_end)
    p.add_argument("--seed", type=int, default=SIM.seed)
    p.add_argument("--save", default=None,
                   help="policy path (default: policies/policy_tabular_four_feature.pkl)")
    p.add_argument("--no-save", dest="no_save", action="store_true")
    p.add_argument("--load", default=None, help="load a saved four-feature policy")
    p.add_argument("--output-dir", dest="output_dir", default=SIM.output_dir,
                   help="where the training log and chart go (default: runs/)")
    p.add_argument("--name", default=None,
                   help="archive the training run to the gallery under this title")
    p.add_argument("--no-archive", dest="no_archive", action="store_true",
                   help="never archive (the default unless --name is given)")
    return p.parse_args(argv)


if __name__ == "__main__":
    train(parse_args())
