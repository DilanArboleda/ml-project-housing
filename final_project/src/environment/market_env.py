"""
Multi-agent market environment for medical real estate.

MVP version: one buyer and one seller negotiate over a single property.
Phase 2 will add a broker agent.

State (shared observation, shape = feature_dim + 3):
    [size, age, location, compliance, equipment, zoning, trend, demand,
     current_bid_normalized, listing_price_normalized, time_remaining]

Action spaces:
    buyer  : 4 discrete (0=no bid, 1=low, 2=mid, 3=high)
    seller : 4 discrete (0=no sell, 1=accept, 2=counter, 3=withdraw)

Rewards:
    buyer  : (true_value - price_paid) - compliance_penalty
    seller : (price_received - reservation_price)
"""
from __future__ import annotations
from typing import Any, Dict, Tuple
import numpy as np
import gymnasium as gym
from gymnasium import spaces


class MedicalMarketEnv(gym.Env):
    """Two-agent (buyer, seller) market environment."""

    metadata = {"render_modes": ["human"]}

    def __init__(self, config):
        super().__init__()
        self.config = config

        # Shared observation: 8 property features + 3 negotiation signals
        obs_dim = config.feature_dim + 3
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(obs_dim,), dtype=np.float32
        )
        self.buyer_action_space = spaces.Discrete(config.buyer_action_dim)
        self.seller_action_space = spaces.Discrete(config.seller_action_dim)
        self.action_space = self.buyer_action_space  # for gym compatibility

        self.rng = np.random.default_rng(config.seed)
        self.reset()

    # ----- helpers -----
    def _sample_property(self) -> np.ndarray:
        """Sample a property with features in [-1, 1]."""
        return self.rng.uniform(-1, 1, size=self.config.feature_dim).astype(np.float32)

    def _true_value(self, features: np.ndarray) -> float:
        """
        Ground-truth value function (unknown to agents).
        Features in [-1, 1]; value in [0.3x, 2.0x] the base price.
        """
        lo, hi = self.config.initial_price_range
        base = 0.5 * (lo + hi)
        multiplier = (
            1.0
            + 0.30 * features[0]   # size_sqft
            + 0.10 * features[1]   # age_years (older = slightly cheaper)
            + 0.25 * features[2]   # location_score
            + 0.20 * features[3]   # compliance_score
            + 0.15 * features[4]   # medical_equipment_score
            + 0.10 * features[5]   # zoning_score
            + 0.05 * features[6]   # market_trend
            + 0.10 * features[7]   # demand_index
        )
        multiplier = np.clip(multiplier, 0.3, 2.0)
        return float(base * multiplier)

    def _build_obs(self) -> np.ndarray:
        return np.concatenate([
            self.current_property,
            [self.current_bid / self.config.initial_price_range[1],
             self.listing_price / self.config.initial_price_range[1],
             self.time_remaining / self.config.max_steps_per_episode],
        ]).astype(np.float32)

    # ----- gym API -----
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.current_property = self._sample_property()
        self.true_value = self._true_value(self.current_property)
        self.listing_price = self.true_value * self.rng.uniform(1.0, 1.3)
        self.reservation_price = self.true_value * self.rng.uniform(0.7, 0.95)
        self.current_bid = 0.0
        self.time_remaining = self.config.max_steps_per_episode
        self.done = False
        self.last_buyer_reward = 0.0
        self.last_seller_reward = 0.0

        return self._build_obs(), {}

    def step(self, action: Tuple[int, int]):
        """
        Parameters
        ----------
        action : (buyer_action, seller_action)

        Returns
        -------
        obs, reward, terminated, truncated, info
        """
        buyer_action, seller_action = action
        buyer_reward, seller_reward = 0.0, 0.0
        info: Dict[str, Any] = {"deal": False, "price": 0.0}

        # --- Buyer places a bid ---
        if buyer_action == 0:
            bid = 0.0
        elif buyer_action == 1:
            bid = self.listing_price * 0.70
        elif buyer_action == 2:
            bid = self.listing_price * 0.85
        else:
            bid = self.listing_price * 1.00

        # --- Seller responds ---
        if seller_action == 0:  # no sell
            if bid > 0:
                seller_reward = self.config.reward_seller_unsold_penalty
        elif seller_action == 1:  # accept
            if bid >= self.reservation_price:
                deal_price = bid
                info["deal"], info["price"] = True, deal_price
                buyer_reward = (self.true_value - deal_price) / 1e5
                seller_reward = (deal_price - self.reservation_price) / 1e5
                # compliance penalty for buyer
                if self.current_property[3] < self.config.compliance_threshold:
                    buyer_reward += self.config.reward_buyer_compliance_penalty
                self.done = True
            else:
                # accepting below reservation is illegal
                seller_reward = -0.5
                buyer_reward = -0.1
        elif seller_action == 2:  # counter
            if bid > 0:
                self.listing_price = 0.5 * (self.listing_price + bid) * 1.05
        else:  # withdraw
            seller_reward = -0.2
            self.done = True

        if bid > 0:
            self.current_bid = bid
        self.time_remaining -= 1
        if self.time_remaining <= 0:
            self.done = True

        obs = self._build_obs()
        terminated = self.done
        truncated = False
        return obs, (buyer_reward, seller_reward), terminated, truncated, info

    def render(self):
        print(f"[Market] Property={self.current_property.round(2)}")
        print(f"         True value=${self.true_value:,.0f} | "
              f"Listing=${self.listing_price:,.0f} | "
              f"Reservation=${self.reservation_price:,.0f}")
        print(f"         Bid=${self.current_bid:,.0f} | "
              f"Time left={self.time_remaining}")