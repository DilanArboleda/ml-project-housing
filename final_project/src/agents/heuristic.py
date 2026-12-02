"""
Heuristic baseline agents (Workshop 1 transfer).
Non-learning baselines against which the RL agents are compared.

Observation layout (both agents, shape = feature_dim + 6 = 14):
    [0:8]  property features   [8] bid   [9] listing   [10] time   [11] private
    [12:14] x10-scaled relative price ratios (obs[12] = seller net_bid/reservation - 1)
    private = buyer's value estimate (buyer) / reservation price (seller) / broker estimate
All prices are normalised by the same price_scale.

All agents accept `greedy` so they are interchangeable with DQNAgent.act().
"""
from __future__ import annotations
import numpy as np

BID, LISTING, TIME, PRIVATE, REL_BID = 8, 9, 10, 11, 12
COMPLIANCE_IDX = 3
# Must match BID_FRACTIONS in market_env.py (index = buyer action)
BID_FRACTIONS = (0.0, 0.65, 0.75, 0.85)


class HeuristicBuyer:
    """Fixed rule: always bid the mid level (75% of listing)."""
    def act(self, obs: np.ndarray, greedy: bool = True, info: dict | None = None) -> int:
        return 2


class FixedBuyer:
    """Configurable fixed-bid rule (1=65%L, 2=75%L, 3=85%L)."""
    def __init__(self, bid_action: int = 2):
        self.bid_action = int(bid_action)

    def act(self, obs: np.ndarray, greedy: bool = True, info: dict | None = None) -> int:
        return self.bid_action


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


class CMABuyer:
    """
    W1 Comparable Market Analysis + W6 Compliance-Aware Buyer:
    Adjusts estimated true value for expected regulatory remediation cost when
    compliance score c = (obs[3] + 1) / 2 < threshold, then bids the highest
    profitable fraction <= margin * net_estimated_value.
    """
    def __init__(
        self,
        compliance_threshold: float = 0.70,
        remediation_rate: float = 0.30,
        safety_margin: float = 0.95,
    ):
        self.compliance_threshold = compliance_threshold
        self.remediation_rate = remediation_rate
        self.safety_margin = safety_margin

    def act(self, obs: np.ndarray, greedy: bool = True, info: dict | None = None) -> int:
        listing, est = float(obs[LISTING]), float(obs[PRIVATE])
        c = (float(obs[COMPLIANCE_IDX]) + 1.0) / 2.0
        gap = max(0.0, self.compliance_threshold - c)
        net_value_est = est * (1.0 - self.remediation_rate * gap)
        for level in (3, 2, 1):
            if BID_FRACTIONS[level] * listing <= self.safety_margin * net_value_est:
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


class Markup120Seller:
    """
    W1 Reservation-Markup Rule ('seller pide 1.2x valor'):
    Requires net bid >= markup * reservation_price (1.20x) to accept immediately.
    If `concede_late` is True and remaining time <= 0.25 (last 25% of rounds),
    accepts any bid covering reservation (obs[12] >= 0) or concedes listing toward bid.
    """
    def __init__(self, markup: float = 1.20, concede_late: bool = True):
        self.markup = float(markup)
        self.concede_late = bool(concede_late)

    def act(self, obs: np.ndarray, greedy: bool = True, info: dict | None = None) -> int:
        if obs[BID] <= 0:
            return 0  # hold when no bid forwarded
        # obs[12] = 10 * (net_bid / reservation - 1) => net_bid / reservation = 1 + obs[12]/10
        net_ratio = 1.0 + float(obs[REL_BID]) / 10.0
        if net_ratio >= self.markup:
            return 1  # accept at >= 1.2x reservation
        if self.concede_late and float(obs[TIME]) <= 0.25:
            if net_ratio >= 1.0:
                return 1  # accept at reservation near deadline
            return 2      # concede listing halfway to bid
        return 0          # hold


class HeuristicBroker:
    """Fixed rule: always forward the bid and charge the mid commission (action 2 = 4%)."""
    def act(self, obs: np.ndarray, greedy: bool = True, info: dict | None = None) -> int:
        return 2


class FixedBroker:
    """Configurable fixed-commission rule (1=2%, 2=4%, 3=6%)."""
    def __init__(self, fee_action: int = 2):
        self.fee_action = int(fee_action)

    def act(self, obs: np.ndarray, greedy: bool = True, info: dict | None = None) -> int:
        return self.fee_action


def get_heuristic_suite(name: str = "standard", use_broker: bool = False) -> dict:
    """Return a named dictionary of W1 baseline agents."""
    suites = {
        "standard": lambda: {
            "buyer": HeuristicBuyer(),
            "seller": HeuristicSeller(),
            **({"broker": HeuristicBroker()} if use_broker else {}),
        },
        "markup_120": lambda: {
            "buyer": FixedBuyer(bid_action=2),
            "seller": Markup120Seller(markup=1.20, concede_late=False),
            **({"broker": FixedBroker(fee_action=2)} if use_broker else {}),
        },
        "cma_adaptive": lambda: {
            "buyer": CMABuyer(),
            "seller": Markup120Seller(markup=1.20, concede_late=True),
            **({"broker": FixedBroker(fee_action=1)} if use_broker else {}),
        },
    }
    if name not in suites:
        raise ValueError(f"Unknown heuristic suite '{name}'. Choose from {list(suites)}")
    return suites[name]()
