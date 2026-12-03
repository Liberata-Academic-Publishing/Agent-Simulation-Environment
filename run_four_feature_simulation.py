"""Run the full simulation with four-feature discrete RL agents.

A thin wrapper around run_simulation.py: same flags, terminal summary, charts
and gallery archiving. Two things differ:

* the review paradigm is always discrete;
* the environment is ``FourFeatureEnvironment``, which lets RL agents make
  their Q decision before merit-based market clearing (otherwise the policy
  is never consulted; see FourFeatureRLAgent.py);
* ``--rl-agents`` are built as ``FourFeatureRLAgent`` (paper progress, best
  offered share, reputation, best paper quality) instead of the 11-feature
  ``DiscreteQLearningAgent``. They load policies/policy_tabular_four_feature.pkl
  (train it with train_four_feature_rl.py); --rl-policy PATH and
  --rl-from-scratch work as usual. They are tabular only.

Other groups (--heuristic-agents, --random-agents, ...) behave exactly as in
run_simulation.py. Note that --low-talent-rl-agents still builds the original
11-feature discrete agents. A bucket-use report for the four features prints
at the end (summed over every seed when --seeds is used).

Usage:
    python run_four_feature_simulation.py --heuristic-agents 20 --rl-agents 20 \\
        --random-agents 20 --name "four-feature discrete RL"
    python run_four_feature_simulation.py --rl-agents 20 --heuristic-agents 20 --no-archive
"""

from __future__ import annotations

import os
import pickle
import sys

import run_simulation
from config import SIM
from FourFeatureRLAgent import (
    FeatureStats,
    FourFeatureEnvironment,
    FourFeatureRLAgent,
    FourFeatureTabularQ,
    default_four_feature_policy_path,
)


def build_four_feature_rl_agents(
    count: int,
    *,
    backend_kind: str,
    policy_path: str | None,
    freeze: bool,
    talent_min: float = SIM.talent_min,
    talent_max: float = SIM.talent_max,
) -> list[FourFeatureRLAgent]:
    """Drop-in replacement for run_simulation.build_discrete_rl_agents."""
    if count <= 0:
        return []
    if backend_kind != "tabular":
        sys.exit("Four-feature RL agents are tabular only; drop --rl-backend.")

    loaded = bool(policy_path) and os.path.exists(policy_path)
    if policy_path and not loaded:
        print(f"Four-feature RL: policy {policy_path} not found; starting from scratch.")

    agents: list[FourFeatureRLAgent] = []
    for i in range(count):
        backend = FourFeatureTabularQ()
        if loaded:
            try:
                backend.load(policy_path)
            except (ValueError, EOFError, OSError, KeyError, pickle.UnpicklingError) as exc:
                if i == 0:
                    print(f"Four-feature RL: cannot use {policy_path} ({exc}); "
                          "starting from scratch.")
                loaded = False
                backend = FourFeatureTabularQ()
        agents.append(
            FourFeatureRLAgent(
                intrinsic_talent=run_simulation._talent_for(
                    i, count, talent_min=talent_min, talent_max=talent_max
                ),
                forecast_horizon_timesteps=SIM.forecast_horizon_timesteps,
                name=f"RL Agent {i + 1}",
                backend=backend,
                gamma=SIM.rl_gamma,
                epsilon=0.0 if freeze else SIM.rl_epsilon,
                learning=not freeze,
            )
        )

    source = f"loaded {policy_path}" if loaded else "starting from scratch"
    mode = "frozen (greedy)" if freeze else "learning online"
    print(f"Four-feature RL: {count} agents, {source}, {mode}.")
    return agents


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    # Discrete by default; a later --review-paradigm on the command line wins,
    # so check what argparse ends up with.
    argv = ["--review-paradigm", "discrete", *argv]
    if run_simulation.parse_args(argv).review_paradigm != "discrete":
        sys.exit("run_four_feature_simulation.py only runs the discrete review paradigm.")

    # Swap the discrete RL builder, its default policy path and the environment
    # for the four-feature versions; run_simulation looks them up at call time.
    # FourFeatureEnvironment lets the RL agents decide before merit-based market
    # clearing (see FourFeatureRLAgent.py); other agents behave as before.
    run_simulation.Environment = FourFeatureEnvironment
    run_simulation.build_discrete_rl_agents = build_four_feature_rl_agents
    run_simulation.default_discrete_policy_path = (
        lambda backend_kind: default_four_feature_policy_path()
    )
    try:
        import visualize

        visualize.OVERVIEW_GROUPS.setdefault("FourFeatureRLAgent", "RL (4 features)")
    except ImportError:
        pass

    stats = FeatureStats()
    FourFeatureRLAgent.stats = stats
    run_simulation.main(argv)
    FourFeatureRLAgent.stats = None
    if stats.decisions:
        print(stats.report())


if __name__ == "__main__":
    main()
