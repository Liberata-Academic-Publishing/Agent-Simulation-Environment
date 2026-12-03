"""Discrete-mode Q-learning agent that observes only four features.

Same 3-action marketplace policy (write / bad-faith claim / good-faith claim),
reward and paper targeting as ``DiscreteQLearningAgent``. Only the state
changes, to the four features that move the phase-space decision boundaries:

0. paper progress (pi)  -- fraction of the current paper done
1. best offered share   -- share offered on the best-scoring claimable paper
2. reputation           -- ``peer_review_epsilon_history`` (sets future offers)
3. best paper quality   -- quality of that same paper

The Q-table is tabular. Bucket settings come from the ``rl4_*`` fields in
config.py: progress, reputation and quality are split into evenly spaced
buckets; the share is log10-scaled, because offers bunch at the low end, and
"no claimable paper" gets its own share bucket. Reputation has its own, finer
bucket count, so the small shift from one review can change the state. Values
outside a range clip into the end bucket.

Saved policies record the bucket settings, and a policy trained with different
settings is rejected on load. Train with ``train_four_feature_rl.py``; run a
full simulation with ``run_four_feature_simulation.py``.

Use ``FourFeatureEnvironment``, not ``Environment``. With merit-based market
clearing on (``use_merit_market_clearing``, the default), the plain discrete
marketplace assigns papers through ``would_claim_paper`` and never calls
``choose_marketplace_action``, so the Q-policy would never decide or learn and
the agent would act like a heuristic. ``FourFeatureEnvironment`` asks each
agent for its Q decision just before clearing; the agent then bids only for the
paper it chose to claim, and claims it with the review kind it chose.
"""

from __future__ import annotations

import math
import os
import pickle
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass

import numpy as np

import config
from DiscreteQLearningAgent import (
    DISCRETE_REVIEW_PARADIGM,
    NUM_DISCRETE_ACTIONS,
    DiscreteQLearningAgent,
)
from Environment import Environment
from Paper import Paper

FEATURE_NAMES = ("paper_progress", "offered_share", "reputation", "paper_quality")
NUM_FEATURES = len(FEATURE_NAMES)
NO_OFFER_BUCKET = 0  # share bucket used when there is no claimable paper


def default_four_feature_policy_path() -> str:
    """Where ``train_four_feature_rl.py`` saves and the run script loads."""
    return os.path.join(config.SIM.policies_dir, "policy_tabular_four_feature.pkl")


def _even_bucket(value: float, low: float, high: float, buckets: int) -> int:
    """Bucket index for ``value`` split evenly over [low, high], clipped."""
    frac = (value - low) / (high - low)
    return min(max(int(math.floor(frac * buckets)), 0), buckets - 1)


def _log_bucket(value: float, low: float, high: float, buckets: int) -> int:
    """Bucket index for ``value`` split evenly over [log low, log high], clipped."""
    if value <= low:
        return 0
    frac = (math.log10(value) - math.log10(low)) / (math.log10(high) - math.log10(low))
    return min(max(int(math.floor(frac * buckets)), 0), buckets - 1)


@dataclass(frozen=True)
class BucketSpec:
    """Bucket counts and feature ranges; mirrors the ``rl4_*`` config fields.

    ``buckets`` applies to progress, share and quality; reputation has its own
    count, ``reputation_buckets``.
    """

    buckets: int
    reputation_buckets: int
    share_min: float
    share_max: float
    reputation_min: float
    reputation_max: float
    quality_min: float
    quality_max: float

    def __post_init__(self) -> None:
        if self.buckets < 1:
            raise ValueError("rl4_buckets must be at least 1")
        if self.reputation_buckets < 1:
            raise ValueError("rl4_reputation_buckets must be at least 1")
        if not 0.0 < self.share_min < self.share_max:
            raise ValueError("need 0 < rl4_share_min < rl4_share_max")
        if not self.reputation_min < self.reputation_max:
            raise ValueError("need rl4_reputation_min < rl4_reputation_max")
        if not self.quality_min < self.quality_max:
            raise ValueError("need rl4_quality_min < rl4_quality_max")

    @classmethod
    def from_config(cls) -> "BucketSpec":
        sim = config.SIM
        return cls(
            buckets=int(sim.rl4_buckets),
            reputation_buckets=int(sim.rl4_reputation_buckets),
            share_min=float(sim.rl4_share_min),
            share_max=float(sim.rl4_share_max),
            reputation_min=float(sim.rl4_reputation_min),
            reputation_max=float(sim.rl4_reputation_max),
            quality_min=float(sim.rl4_quality_min),
            quality_max=float(sim.rl4_quality_max),
        )

    def key(self, features: np.ndarray) -> tuple[int, int, int, int]:
        """Tabular state for a raw (progress, share, reputation, quality) vector.

        Quality is 0 only when there is no claimable paper (real papers have
        quality >= ``min_paper_quality``), so it doubles as the has-paper flag.
        Offer buckets are 1..buckets; ``NO_OFFER_BUCKET`` means no paper.
        """
        progress, share, reputation, quality = (float(x) for x in features)
        b = self.buckets
        progress_idx = _even_bucket(progress, 0.0, 1.0, b)
        reputation_idx = _even_bucket(
            reputation, self.reputation_min, self.reputation_max,
            self.reputation_buckets,
        )
        if quality <= 0.0:
            return (progress_idx, NO_OFFER_BUCKET, reputation_idx, 0)
        share_idx = 1 + _log_bucket(share, self.share_min, self.share_max, b)
        quality_idx = _even_bucket(quality, self.quality_min, self.quality_max, b)
        return (progress_idx, share_idx, reputation_idx, quality_idx)

    def bucket_edges(self) -> dict[str, list[float]]:
        """Inner bucket edges in each feature's own units (for reports)."""
        b = self.buckets
        steps = [i / b for i in range(1, b)]
        rep_steps = [i / self.reputation_buckets for i in range(1, self.reputation_buckets)]
        log_lo, log_hi = math.log10(self.share_min), math.log10(self.share_max)
        return {
            "paper_progress": steps,
            "offered_share": [10 ** (log_lo + s * (log_hi - log_lo)) for s in steps],
            "reputation": [
                self.reputation_min + s * (self.reputation_max - self.reputation_min)
                for s in rep_steps
            ],
            "paper_quality": [
                self.quality_min + s * (self.quality_max - self.quality_min)
                for s in steps
            ],
        }


class FourFeatureTabularQ:
    """Tabular Q over the four-feature buckets, with bucket-aware save/load."""

    def __init__(self, alpha: float = 0.1, spec: BucketSpec | None = None):
        self.alpha = alpha
        self.spec = spec if spec is not None else BucketSpec.from_config()
        self.table: dict[tuple[int, ...], np.ndarray] = defaultdict(
            lambda: np.zeros(NUM_DISCRETE_ACTIONS, dtype=np.float64)
        )

    def q_values(self, features: np.ndarray) -> np.ndarray:
        return self.table[self.spec.key(features)]

    def update(self, features: np.ndarray, action: int, target: float) -> None:
        q = self.table[self.spec.key(features)]
        q[action] += self.alpha * (target - q[action])

    def save(self, path: str) -> None:
        with open(path, "wb") as fh:
            pickle.dump(
                {
                    "alpha": self.alpha,
                    "spec": asdict(self.spec),
                    "feature_names": list(FEATURE_NAMES),
                    "review_paradigm": DISCRETE_REVIEW_PARADIGM,
                    "num_actions": NUM_DISCRETE_ACTIONS,
                    "table": dict(self.table),
                },
                fh,
            )

    def load(self, path: str) -> None:
        with open(path, "rb") as fh:
            data = pickle.load(fh)
        if tuple(data.get("feature_names") or ()) != FEATURE_NAMES:
            raise ValueError(f"{path} is not a four-feature policy")
        if int(data.get("num_actions", -1)) != NUM_DISCRETE_ACTIONS:
            raise ValueError(f"{path} has the wrong number of actions")
        if data.get("spec") != asdict(self.spec):
            raise ValueError(
                f"{path} was trained with bucket settings {data.get('spec')}, "
                f"but config.py now has {asdict(self.spec)}; retrain the policy"
            )
        self.alpha = data["alpha"]
        self.table = defaultdict(
            lambda: np.zeros(NUM_DISCRETE_ACTIONS, dtype=np.float64),
            data["table"],
        )


class FeatureStats:
    """Counts how decisions spread over each feature's buckets.

    Used to tune the ``rl4_*`` ranges: a good range leaves no bucket nearly
    empty or holding most decisions, and few values clipped outside it.
    """

    def __init__(self, spec: BucketSpec | None = None):
        self.spec = spec if spec is not None else BucketSpec.from_config()
        self.decisions = 0
        self.with_paper = 0
        self.buckets = {name: Counter() for name in FEATURE_NAMES}
        self.below = Counter()
        self.above = Counter()
        self.states = Counter()

    def record(self, features: np.ndarray) -> None:
        progress, share, reputation, quality = (float(x) for x in features)
        key = self.spec.key(features)
        self.decisions += 1
        self.states[key] += 1
        self.buckets["paper_progress"][key[0]] += 1
        self.buckets["reputation"][key[2]] += 1
        self._range("reputation", reputation, self.spec.reputation_min,
                    self.spec.reputation_max)
        if quality <= 0.0:
            return
        self.with_paper += 1
        self.buckets["offered_share"][key[1]] += 1
        self.buckets["paper_quality"][key[3]] += 1
        self._range("offered_share", share, self.spec.share_min, self.spec.share_max)
        self._range("paper_quality", quality, self.spec.quality_min,
                    self.spec.quality_max)

    def _range(self, name: str, value: float, low: float, high: float) -> None:
        if value < low:
            self.below[name] += 1
        elif value > high:
            self.above[name] += 1

    def report(self, title: str = "Four-feature bucket use") -> str:
        if not self.decisions:
            return f"{title}: no decisions recorded."
        spec = self.spec
        b = spec.buckets
        no_paper = self.decisions - self.with_paper
        visits = sorted(self.states.values())
        median_visits = visits[len(visits) // 2]
        rare = sum(1 for v in visits if v < 30)
        lines = [
            f"\n{title}: {self.decisions:,} decisions, "
            f"{no_paper / self.decisions:.1%} with no claimable paper",
            f"  States: {len(self.states):,} visited, median {median_visits:,} "
            f"visits each, {rare:,} visited fewer than 30 times",
            "  Share of decisions in each bucket, lowest bucket first "
            "(offer and quality: decisions with a claimable paper):",
        ]
        ranges = {
            "paper_progress": "0-1, even",
            "offered_share": f"{spec.share_min:.2%}-{spec.share_max:.2%}, log",
            "reputation": f"{spec.reputation_min:g}-{spec.reputation_max:g}, even",
            "paper_quality": f"{spec.quality_min:g}-{spec.quality_max:g}, even",
        }
        for name in FEATURE_NAMES:
            counts = self.buckets[name]
            if name == "offered_share":
                indices = range(1, b + 1)
            elif name == "reputation":
                indices = range(spec.reputation_buckets)
            else:
                indices = range(b)
            total = sum(counts[i] for i in indices)
            if not total:
                lines.append(f"  {name:15s} ({ranges[name]}): no data")
                continue
            cells = " ".join(f"{counts[i] / total:5.1%}" for i in indices)
            clipped = ""
            if self.below[name] or self.above[name]:
                clipped = (
                    f"  | below range {self.below[name] / total:.1%},"
                    f" above {self.above[name] / total:.1%}"
                )
            lines.append(f"  {name:15s} ({ranges[name]}): {cells}{clipped}")
        return "\n".join(lines)


class FourFeatureRLAgent(DiscreteQLearningAgent):
    """Discrete RL agent that sees paper progress, offer, reputation and quality."""

    # Shared across all instances; the scripts set it to collect bucket use.
    stats: FeatureStats | None = None

    def __init__(self, *args, backend=None, **kwargs):
        if backend is None:
            backend = FourFeatureTabularQ()
        super().__init__(*args, backend=backend, **kwargs)
        self._intended_claim: Paper | None = None

    # ---- merit-based market clearing (see FourFeatureEnvironment) --------- #
    def prepare_market_decision(self) -> None:
        """Make this timestep's Q decision (write / bad / good claim) up front."""
        self._intended_claim = None
        if self.active_review_paper is not None:
            return
        self._intended_claim = self.choose_marketplace_action()

    def would_claim_paper(self, paper: Paper) -> bool:
        """Bid only for the paper the Q-policy chose to claim this timestep."""
        return self.active_review_paper is None and paper is self._intended_claim

    def _features(
        self, best_share: float, best_ac: float, best_quality: float
    ) -> np.ndarray:
        """Raw values; the backend turns them into buckets. ``best_ac`` is unused."""
        features = np.array(
            [
                min(self.paper_progress / self.paper_completion_threshold(), 1.0),
                best_share,
                self.peer_review_epsilon_history,
                best_quality,
            ],
            dtype=np.float64,
        )
        if FourFeatureRLAgent.stats is not None:
            FourFeatureRLAgent.stats.record(features)
        return features


class FourFeatureEnvironment(Environment):
    """Environment in which discrete RL agents decide before market clearing.

    With ``use_merit_market_clearing`` on, ``Environment`` assigns papers from
    each agent's ``would_claim_paper`` / ``claim_preference_score`` and never
    calls ``choose_marketplace_action``. This subclass first asks every agent
    that has ``prepare_market_decision`` for its Q decision, so the RL agent
    bids only when its policy chose to claim. Contested papers still go to the
    highest ``claim_preference_score``; an agent that loses writes instead.
    Without merit clearing the base class already calls
    ``choose_marketplace_action``, so nothing changes.
    """

    def _clear_review_market(self) -> None:
        if (
            self.review_paradigm == DISCRETE_REVIEW_PARADIGM
            and self.use_merit_market_clearing
        ):
            for agent in self.agents:
                prepare = getattr(agent, "prepare_market_decision", None)
                if prepare is not None:
                    agent.current_timestep = self.timestep
                    prepare()
        super()._clear_review_market()
