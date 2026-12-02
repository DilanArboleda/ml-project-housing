
"""
Heuristic baseline agents (Workshop 1 transfer).

Non-learning policies against which the reinforcement learning
agents are evaluated.

Observation layout (14 base dimensions or 78 with the autoencoder):
    [0:8]   Interpretable property features
    [8]     Visible bid
    [9]     Listing price
    [10]    Remaining negotiation time
    [11]    Private agent information
    [12:14] Relative price ratios, scaled by a factor of 10
    [14:]   Optional autoencoder latent representation

Private information depends on the agent:
    Buyer: estimated property value.
    Seller: reservation price.
    Broker: estimated property value.

For the seller, obs[12] represents:
    10 * (net_bid / reservation_price - 1)

All prices are normalized using the environment price scale.

The agents accept the `greedy` argument for compatibility with
DQNAgent.act().
"""

from __future__ import annotations

import numpy as np


BID, LISTING, TIME, PRIVATE, REL_BID = 8, 9, 10, 11, 12
COMPLIANCE_IDX = 3

# Must match the buyer action fractions in market_env.py.
BID_FRACTIONS = (0.0, 0.65, 0.75, 0.85)


class HeuristicBuyer:
    """Fixed rule: always bid 75% of the listing price."""

    def act(
        self,
        obs: np.ndarray,
        greedy: bool = True,
        info: dict | None = None,
    ) -> int:
        return 2


class FixedBuyer:
    """Configurable fixed-bid rule (1=65%L, 2=75%L, 3=85%L)."""

    def __init__(self, bid_action: int = 2):
        self.bid_action = int(bid_action)

    def act(
        self,
        obs: np.ndarray,
        greedy: bool = True,
        info: dict | None = None,
    ) -> int:
        return self.bid_action


class ValueAwareBuyer:
    """
    Comparable-market-analysis rule.

    Select the highest bid level that remains below or equal to
    95% of the buyer's estimated property value.

    Pass if no available bid satisfies this condition.

    This policy does not account for the seller's reservation
    price or compliance remediation costs.
    """

    def act(
        self,
        obs: np.ndarray,
        greedy: bool = True,
        info: dict | None = None,
    ) -> int:
        listing, est = obs[LISTING], obs[PRIVATE]

        for level in (3, 2, 1):
            if BID_FRACTIONS[level] * listing <= 0.95 * est:
                return level

        return 0


class CMABuyer:
    """
    W1 Comparable Market Analysis and W6 compliance-aware buyer.

    Adjust the estimated property value according to the expected
    regulatory remediation cost when compliance falls below the
    configured threshold.

    Select the highest available bid that does not exceed the
    safety margin applied to the estimated net property value.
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

    def act(
        self,
        obs: np.ndarray,
        greedy: bool = True,
        info: dict | None = None,
    ) -> int:
        listing = float(obs[LISTING])
        est = float(obs[PRIVATE])

        compliance = (float(obs[COMPLIANCE_IDX]) + 1.0) / 2.0
        gap = max(0.0, self.compliance_threshold - compliance)

        net_value_est = est * (1.0 - self.remediation_rate * gap)

        for level in (3, 2, 1):
            if (
                BID_FRACTIONS[level] * listing
                <= self.safety_margin * net_value_est
            ):
                return level

        return 0


class HeuristicSeller:
    """
    Accept any positive bid whose net proceeds meet or exceed
    the seller's reservation price.

    With a broker, net proceeds account for the commission.
    Without a broker, acceptance requires bid >= reservation.
    """

    def act(
        self,
        obs: np.ndarray,
        greedy: bool = True,
        info: dict | None = None,
    ) -> int:
        if obs[BID] > 0 and obs[REL_BID] >= 0:
            return 1

        return 0


class Markup120Seller:
    """
    W1 reservation-markup rule.

    Accept immediately when the net bid reaches the configured
    markup of the reservation price.

    When late concessions are enabled, the seller accepts any
    bid covering its reservation price during the final 25%
    of the negotiation horizon, or concedes toward the bid.
    """

    def __init__(
        self,
        markup: float = 1.20,
        concede_late: bool = True,
    ):
        self.markup = float(markup)
        self.concede_late = bool(concede_late)

    def act(
        self,
        obs: np.ndarray,
        greedy: bool = True,
        info: dict | None = None,
    ) -> int:
        if obs[BID] <= 0:
            return 0

        # Recover the net bid-to-reservation ratio from the
        # relative price feature scaled by a factor of 10.
        net_ratio = 1.0 + float(obs[REL_BID]) / 10.0

        if net_ratio >= self.markup:
            return 1

        if self.concede_late and float(obs[TIME]) <= 0.25:
            if net_ratio >= 1.0:
                return 1

            return 2

        return 0


class HeuristicBroker:
    """Forward every positive bid and charge a fixed 4% commission."""

    def act(
        self,
        obs: np.ndarray,
        greedy: bool = True,
        info: dict | None = None,
    ) -> int:
        return 2


class FixedBroker:
    """Configurable fixed-commission rule (1=2%, 2=4%, 3=6%)."""

    def __init__(self, fee_action: int = 2):
        self.fee_action = int(fee_action)

    def act(
        self,
        obs: np.ndarray,
        greedy: bool = True,
        info: dict | None = None,
    ) -> int:
        return self.fee_action


def get_heuristic_suite(
    name: str = "standard",
    use_broker: bool = False,
) -> dict:
    """Return a named dictionary of W1 baseline agents."""

    suites = {
        "standard": lambda: {
            "buyer": HeuristicBuyer(),
            "seller": HeuristicSeller(),
            **(
                {"broker": HeuristicBroker()}
                if use_broker
                else {}
            ),
        },
        "markup_120": lambda: {
            "buyer": FixedBuyer(bid_action=2),
            "seller": Markup120Seller(
                markup=1.20,
                concede_late=False,
            ),
            **(
                {"broker": FixedBroker(fee_action=2)}
                if use_broker
                else {}
            ),
        },
        "cma_adaptive": lambda: {
            "buyer": CMABuyer(),
            "seller": Markup120Seller(
                markup=1.20,
                concede_late=True,
            ),
            **(
                {"broker": FixedBroker(fee_action=1)}
                if use_broker
                else {}
            ),
        },
    }

    if name not in suites:
        raise ValueError(
            f"Unknown heuristic suite '{name}'. "
            f"Choose from {list(suites)}"
        )

    return suites[name]()
