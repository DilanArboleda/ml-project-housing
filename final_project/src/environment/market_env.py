"""
Multi-agent market environment for medical real estate (turn-based).

One buyer and one seller negotiate over a single property. Each round has two
turns, in the style of PettingZoo's AEC API (Terry et al., 2021):

    1. buyer  observes its state and places a bid      -> env.step_buyer(a_b)
    2. seller observes the bid and responds            -> env.step_seller(a_s)

Phase 2 will insert a broker turn between the two.

Observations (float32, all prices normalised by `price_scale`):
    shared  : 8 property features in [-1, 1]
              + current bid + listing price + time remaining (fraction)
    private : buyer  -> its noisy value estimate of the property
              seller -> its reservation price
    => both agents get a vector of shape (feature_dim + 4,)

Action spaces:
    buyer  : 0=pass, 1=bid 65% of listing, 2=bid 75%, 3=bid 85%
    seller : 0=hold, 1=accept, 2=concede (move listing halfway to the bid),
             3=withdraw

Rewards (in units of config.reward_scale USD):
    deal      buyer : true_value - price - remediation_cost
              seller: price - reservation
    no deal   both pay step_cost per round; expiry_penalty at the deadline;
              a seller withdrawal costs both what waiting out the deadline
              would have cost (so withdrawing is never a cheap exit).

Design notes
    * Rewards are linear in surplus (no cliffs), so accepting below the
      reservation is just a bad trade, not an illegal move.
    * Doing nothing is never free (step_cost + expiry_penalty), which removes
      the "nobody trades" zero-reward attractor.
    * Compliance c = (feature[3] + 1) / 2 in [0, 1]. If c < threshold the buyer
      pays remediation = rate * (threshold - c) * true_value.
"""
from __future__ import annotations
from typing import Any, Dict, Tuple
import numpy as np
import gymnasium as gym
from gymnasium import spaces

# index = buyer action. Grid chosen so a buyer with perfect information about
# the seller's reservation would capture ~50% of the joint surplus (the original
# 70/85/100% grid gave the buyer only ~16%, so the buyer had no reason to trade).
BID_FRACTIONS = (0.0, 0.65, 0.75, 0.85)


class MedicalMarketEnv(gym.Env):
    """Two-agent (buyer, seller) turn-based market environment."""

    metadata = {"render_modes": ["human"]}

    def __init__(self, config):
        super().__init__()
        self.config = config
        lo, hi = config.initial_price_range
        self.price_scale = float(hi)
        self.base_price = 0.5 * (lo + hi)

        obs_dim = config.feature_dim + 4
        self.obs_dim = obs_dim
        self.observation_space = spaces.Box(
            low=-2.0, high=2.0, shape=(obs_dim,), dtype=np.float32
        )
        self.buyer_action_space = spaces.Discrete(config.buyer_action_dim)
        self.seller_action_space = spaces.Discrete(config.seller_action_dim)
        self.action_space = self.buyer_action_space  # gym compatibility

        self.rng = np.random.default_rng(config.seed)
        self.reset()

    # ------------------------------------------------------------------ #
    # helpers
    # ------------------------------------------------------------------ #
    def _sample_property(self) -> np.ndarray:
        return self.rng.uniform(-1, 1, size=self.config.feature_dim).astype(np.float32)

    def _true_value(self, f: np.ndarray) -> float:
        """Ground-truth value (hidden from agents). Value in [0.3x, 2.0x] base."""
        multiplier = (
            1.0
            + 0.30 * f[0]   # size_sqft
            + 0.10 * f[1]   # age_years
            + 0.25 * f[2]   # location_score
            + 0.20 * f[3]   # compliance_score
            + 0.15 * f[4]   # medical_equipment_score
            + 0.10 * f[5]   # zoning_score
            + 0.05 * f[6]   # market_trend
            + 0.10 * f[7]   # demand_index
        )
        return float(self.base_price * np.clip(multiplier, 0.3, 2.0))

    @staticmethod
    def compliance_score(f: np.ndarray) -> float:
        return float((f[3] + 1.0) / 2.0)

    def _remediation_cost(self) -> float:
        gap = max(0.0, self.config.compliance_threshold - self.compliance_score(self.current_property))
        return self.config.compliance_remediation_rate * gap * self.true_value

    def _market_obs(self) -> np.ndarray:
        return np.concatenate([
            self.current_property,
            [self.current_bid / self.price_scale,
             self.listing_price / self.price_scale,
             self.time_remaining / self.config.max_steps_per_episode],
        ]).astype(np.float32)

    def buyer_obs(self) -> np.ndarray:
        return np.append(self._market_obs(), self.buyer_value_estimate / self.price_scale
                         ).astype(np.float32)

    def seller_obs(self) -> np.ndarray:
        return np.append(self._market_obs(), self.reservation_price / self.price_scale
                         ).astype(np.float32)

    # ------------------------------------------------------------------ #
    # API
    # ------------------------------------------------------------------ #
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.current_property = self._sample_property()
        self.true_value = self._true_value(self.current_property)
        self.listing_price = self.true_value * self.rng.uniform(1.0, 1.3)
        self.reservation_price = self.true_value * self.rng.uniform(0.7, 0.95)
        self.buyer_value_estimate = self.true_value * (
            1.0 + self.rng.normal(0.0, self.config.buyer_value_noise))
        self.current_bid = 0.0
        self.time_remaining = self.config.max_steps_per_episode
        self.done = False
        return self.buyer_obs(), {}

    def step_buyer(self, buyer_action: int) -> np.ndarray:
        """Buyer places a bid. Returns the seller's observation (bid visible)."""
        self.current_bid = float(BID_FRACTIONS[int(buyer_action)] * self.listing_price)
        return self.seller_obs()

    def step_seller(self, seller_action: int):
        """
        Seller responds to the current bid and the round is resolved.

        Returns
        -------
        buyer_obs_next, (buyer_reward, seller_reward), terminated, truncated, info
        """
        cfg = self.config
        bid = self.current_bid
        rb = rs = -cfg.step_cost
        info: Dict[str, Any] = {"deal": False, "price": 0.0, "bid": bid,
                                "listing": self.listing_price,
                                "true_value": self.true_value,
                                "reservation": self.reservation_price,
                                "compliance": self.compliance_score(self.current_property),
                                "withdrew": False, "expired": False}

        if seller_action == 1 and bid > 0:                       # accept
            price = bid
            remediation = self._remediation_cost()
            rb = (self.true_value - price - remediation) / cfg.reward_scale
            rs = (price - self.reservation_price) / cfg.reward_scale
            info.update(deal=True, price=price, remediation=remediation,
                        price_ratio=price / self.true_value)
            self.done = True
        elif seller_action == 2 and bid > 0:                     # concede
            self.listing_price = 0.5 * (self.listing_price + bid)
        elif seller_action == 3:                                 # withdraw
            # Walking away costs exactly what waiting out the deadline would cost
            # (remaining step costs + expiry penalty). Otherwise withdrawing is a
            # cheap exit that beats holding whenever deals look unlikely, and the
            # seller collapses to "withdraw at round 1" (seen in the 500-episode run).
            walk_cost = cfg.expiry_penalty + cfg.step_cost * self.time_remaining
            rs = rb = -walk_cost
            info["withdrew"] = True
            self.done = True
        # seller_action == 0 (hold) or invalid accept/concede with no bid -> no-op

        if not self.done:
            self.time_remaining -= 1
            if self.time_remaining <= 0:
                rb -= cfg.expiry_penalty
                rs -= cfg.expiry_penalty
                info["expired"] = True
                self.done = True

        # The deadline is observed (time_remaining), so a timeout is a true
        # terminal state of the game, not a truncation.
        return self.buyer_obs(), (rb, rs), self.done, False, info

    def render(self):
        print(f"[Market] Property={self.current_property.round(2)}")
        print(f"         True value=${self.true_value:,.0f} | "
              f"Listing=${self.listing_price:,.0f} | "
              f"Reservation=${self.reservation_price:,.0f}")
        print(f"         Bid=${self.current_bid:,.0f} | Time left={self.time_remaining}")