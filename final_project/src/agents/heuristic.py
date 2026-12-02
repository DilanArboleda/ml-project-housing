"""
Heuristic baseline agents (Workshop 1 transfer).

Non-learning policies against which the reinforcement learning
agents are evaluated.

Observation layout:
    [0:8]  Interpretable property features
    [8]    Visible bid
    [9]    Listing price
    [10]   Remaining negotiation time
    [11]   Private agent information
    [12:14] Relative price ratios
    [14:]  Optional autoencoder latent representation

All prices are normalized using the environment price scale.

The agents accept the `greedy` argument for compatibility with
DQNAgent.act().
"""
from __future__ import annotations
import numpy as np

BID, LISTING, TIME, PRIVATE, REL_BID = 8, 9, 10, 11, 12
# Must match BID_FRACTIONS in market_env.py (index = buyer action)
BID_FRACTIONS = (0.0, 0.65, 0.75, 0.85)


class HeuristicBuyer:
    """Fixed rule: always bid the mid level (75% of listing)."""
    def act(self, obs: np.ndarray, greedy: bool = True, info: dict | None = None) -> int:
        return 2


class ValueAwareBuyer:
    """
    Comparable-market-analysis style rule: bid the highest level whose bid stays
    below 95% of the buyer's own value estimate; pass if even the lowest does not.
    (Ignores the seller's reservation and the compliance remediation cost.)
    """
    def act(self, obs: np.ndarray, greedy: bool = True, info: dict | None = None) -> int:
        listing, est = obs[LISTING], obs[PRIVATE]
        for level in (3, 2, 1):
            if BID_FRACTIONS[level] * listing <= 0.95 * est:
                return level
        return 0


class HeuristicSeller:
    """Fixed rule: accept any bid whose price net of the broker's fee reaches the
    reservation price (obs[12] >= 0), else hold. Without a broker this is exactly
    'bid >= reservation'."""
    def act(self, obs: np.ndarray, greedy: bool = True, info: dict | None = None) -> int:
        if obs[BID] > 0 and obs[REL_BID] >= 0:
            return 1  # accept
        return 0      # hold


class HeuristicBroker:
    """Forward every positive bid and charge a fixed 4% commission."""

    def act(
        self,
        obs: np.ndarray,
        greedy: bool = True,
        info: dict | None = None,
    ) -> int:
        return 2