"""
Heuristic baseline agents (Workshop 1 transfer).
These are the non-learning baselines against which RL agents are compared.
"""
from __future__ import annotations
import numpy as np


class HeuristicBuyer:
    """Fixed rule: always bid at 80% of listing (mid action)."""
    def act(self, obs: np.ndarray, info: dict | None = None) -> int:
        return 2  # mid bid


class HeuristicSeller:
    """Fixed rule: accept any bid above 90% of listing."""
    def act(self, obs: np.ndarray, info: dict | None = None) -> int:
        listing_norm = obs[-2]
        bid_norm = obs[-3]
        if bid_norm >= 0.9 * listing_norm and bid_norm > 0:
            return 1  # accept
        return 0  # wait


class HeuristicBroker:
    """Fixed rule: always charge mid commission."""
    def act(self, obs: np.ndarray, info: dict | None = None) -> int:
        return 2