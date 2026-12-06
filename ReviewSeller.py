"""A quoting component, NOT an additional worker or capital account."""
from __future__ import annotations

import math


class ReviewSeller:
    def __init__(self, owner):
        self.owner = owner
        self.ask_ticks = None

    def quote_ticks(self, config):
        if self.owner.active_review_paper is not None:
            return None
        share = float(self.owner.review_ask_share(config))
        if not math.isfinite(share) or not 0 < share <= 1:
            raise ValueError("review ask must be finite and in (0, 1]")
        ticks = max(1, math.ceil(share / config.market_share_tick - 1e-12))
        if config.market_quote_policy == "fixed":
            return ticks
        low, high = self.bounds(config)
        if self.ask_ticks is None:
            self.ask_ticks = min(high, max(low, ticks))
        return self.ask_ticks

    @staticmethod
    def bounds(config):
        low = max(1, math.ceil(config.market_ask_min_share / config.market_share_tick - 1e-12))
        high = math.floor(config.market_ask_max_share / config.market_share_tick + 1e-12)
        return low, high

    def record_outcome(self, config, matched):
        """Only advertised sellers facing demand receive feedback; busy agents do not."""
        if config.market_quote_policy != "adaptive" or self.ask_ticks is None:
            return
        delta = config.market_ask_increase_ticks if matched else -config.market_ask_decrease_ticks
        low, high = self.bounds(config)
        self.ask_ticks = min(high, max(low, self.ask_ticks + delta))
