"""
Multi-agent market environment for medical real estate (turn-based).

A buyer, a seller and (optionally) a broker negotiate over a single property.
Each round has up to three turns, in the style of PettingZoo's AEC API
(Terry et al., 2021):

    1. buyer  places a bid                      -> env.step_buyer(a_b)
    2. broker withholds it or forwards it with
       a commission (only if config.use_broker) -> env.step_broker(a_k)
    3. seller responds to the forwarded bid     -> env.step_seller(a_s)

`step_buyer` returns the observation of the next actor (broker if present,
otherwise seller); `step_broker` returns the seller's observation.

Observations (float32, shape feature_dim + 6 = 14, same layout for all agents;
prices normalised by `price_scale`):
    0-7   property features in [-1, 1]
    8     bid visible to this agent (see below)
    9     listing price
    10    time remaining (fraction)
    11    private value:  buyer  -> its noisy estimate of the true value
                          seller -> its reservation price
                          broker -> its (less noisy) estimate of the true value
    12-13 x10-scaled price ratios computed from the above
          buyer : own last bid/est-1, est/listing-1
          seller: bid*(1-commission)/reservation-1 (>= 0 means acceptable net of the
                  broker's fee),  listing/reservation-1
          broker: offered bid/est-1,  listing/est-1
    The bid at index 8 is the buyer's own last bid for the buyer, the buyer's
    offered bid for the broker, and the bid forwarded by the broker for the seller.

Action spaces:
    buyer  : 0=pass, 1=bid 65% of listing, 2=bid 75%, 3=bid 85%
    broker : 0=withhold the bid (seller sees no bid this round),
             1/2/3 = forward it and charge commission config.broker_commission_rates[a]
             of the deal price, paid by the seller out of its proceeds
    seller : 0=hold, 1=accept, 2=concede (listing moves halfway to the bid),
             3=withdraw

Rewards (in units of config.reward_scale USD):
    deal      buyer : true_value - price - remediation_cost
              seller: price * (1 - commission) - reservation
              broker: price * commission
    no deal   buyer and seller pay step_cost per round, the broker pays
              broker_step_cost; everybody pays expiry_penalty at the deadline;
              a seller withdrawal costs everybody what waiting out the deadline
              would have cost (so withdrawing is never a cheap exit).

Design notes
    * Rewards are linear in surplus (no cliffs), so accepting below the
      reservation is just a bad trade, not an illegal move.
    * Doing nothing is never free (step_cost + expiry_penalty), which removes
      the "nobody trades" zero-reward attractor.
    * The broker's fee is a percentage of the price, so it earns more when the
      price is higher (aligned with the seller on price), but a higher rate cuts
      the seller's net and makes it reject more bids (the fee/closing trade-off).
      Withholding low bids delays the deal, which costs everybody step costs but
      can push the buyer to bid higher. Whether the broker learns to withhold
      (broker-seller collusion against the buyer) is an emergent-behaviour
      question, not hard-coded.
    * Compliance c = (feature[3] + 1) / 2 in [0, 1]. If c < threshold the buyer
      pays remediation = rate * (threshold - c) * true_value.
"""
from __future__ import annotations
from typing import Any, Dict
import numpy as np
import gymnasium as gym
from gymnasium import spaces

# index = buyer action. Grid chosen so a buyer with perfect information about
# the seller's reservation would capture ~50% of the joint surplus (the original
# 70/85/100% grid gave the buyer only ~16%, so the buyer had no reason to trade).
BID_FRACTIONS = (0.0, 0.65, 0.75, 0.85)


class MedicalMarketEnv(gym.Env):
    """Turn-based market with a buyer, a seller and an optional broker."""

    metadata = {"render_modes": ["human"]}

    # Relative-price features are scaled by REL_SCALE so a 2% margin is ~0.2,
    # not 0.02 (the raw inputs are normalised by 2M and differ by tiny amounts).
    REL_SCALE = 10.0

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.use_broker = bool(getattr(config, "use_broker", False))
        lo, hi = config.initial_price_range
        self.price_scale = float(hi)
        self.base_price = 0.5 * (lo + hi)

        # Optional pool of real (Ames) properties built by src/data/build_property_pool.py.
        # Without it the env samples synthetic properties (original MVP behaviour).
        self.pool = None
        if getattr(config, "pool_path", ""):
            d = np.load(config.pool_path, allow_pickle=False)
            splits = [config.pool_split]
            if config.use_synth and config.pool_split == "val":
                splits.append("synth")
            keep = np.isin(d["split"], splits)
            mult = config.medical_price_multiplier
            self.pool = {"features": d["features"][keep].astype(np.float32),
                         "price": d["price"][keep].astype(np.float64) * mult}
            if "mlp_estimate" in d.files and config.use_mlp_estimate:              # W2 MLP prediction, replaces the synthetic noise
                self.pool["estimate"] = d["mlp_estimate"][keep].astype(np.float64) * mult
            if config.use_latent:
                if "latent" not in d.files:
                    raise ValueError("use_latent needs 'latent' in the pool: run src.models.autoencoder")
                self.pool["latent"] = d["latent"][keep].astype(np.float32)
            self.pool_n = int(keep.sum())
            if self.pool_n == 0 or self.pool["features"].shape[1] != config.feature_dim:
                raise ValueError(f"bad pool: {self.pool_n} rows for split '{config.pool_split}', "
                                 f"{self.pool['features'].shape[1]} features")
        self.property_id = -1

        obs_dim = config.feature_dim + 6 + (config.latent_dim if config.use_latent else 0)
        self.obs_dim = obs_dim

        # Property features are bounded, while normalized prices,
        # relative price ratios and standardized latent codes are unbounded.
        obs_low = np.full(obs_dim, -np.inf, dtype=np.float32)
        obs_high = np.full(obs_dim, np.inf, dtype=np.float32)

        obs_low[:config.feature_dim] = -1.0
        obs_high[:config.feature_dim] = 1.0

        # Remaining negotiation time is a fraction in [0, 1].
        obs_low[10] = 0.0
        obs_high[10] = 1.0

        self.observation_space = spaces.Box(
            low=obs_low,
            high=obs_high,
            dtype=np.float32,
        )

        self.buyer_action_space = spaces.Discrete(config.buyer_action_dim)
        self.seller_action_space = spaces.Discrete(config.seller_action_dim)
        self.broker_action_space = spaces.Discrete(config.broker_action_dim)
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
        rate = (self.config.pool_remediation_rate if self.pool is not None
                else self.config.compliance_remediation_rate)
        return rate * gap * self.true_value

    def _market_obs(self, bid: float) -> np.ndarray:
        return np.concatenate([
            self.current_property,
            [bid / self.price_scale,
             self.listing_price / self.price_scale,
             self.time_remaining / self.config.max_steps_per_episode],
        ]).astype(np.float32)

    def _assemble(self, bid: float, private: float, rel_bid: float, rel_listing: float):
        obs = np.concatenate([self._market_obs(bid), [private / self.price_scale],
                              [self.REL_SCALE * rel_bid, self.REL_SCALE * rel_listing]])
        if self.config.use_latent:                       # W4 code, appended after the 14 base entries
            obs = np.concatenate([obs, self.pool["latent"][self.property_id]])
        return obs.astype(np.float32)

    def buyer_obs(self) -> np.ndarray:
        est, listing, bid = self.buyer_value_estimate, self.listing_price, self.offered_bid
        return self._assemble(bid, est, (bid / est - 1.0) if bid > 0 else 0.0, est / listing - 1.0)

    def broker_obs(self) -> np.ndarray:
        est, listing, bid = self.broker_value_estimate, self.listing_price, self.offered_bid
        return self._assemble(bid, est, (bid / est - 1.0) if bid > 0 else 0.0, listing / est - 1.0)

    def seller_obs(self) -> np.ndarray:
        res, listing, bid = self.reservation_price, self.listing_price, self.current_bid
        net = bid * (1.0 - self.commission_rate)       # what the seller would actually receive
        return self._assemble(bid, res, (net / res - 1.0) if bid > 0 else 0.0, listing / res - 1.0)

    # ------------------------------------------------------------------ #
    # API
    # ------------------------------------------------------------------ #
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        if self.pool is not None:                       # a real property from the pool
            self.property_id = int(self.rng.integers(self.pool_n))
            self.current_property = self.pool["features"][self.property_id]
            self.true_value = float(self.pool["price"][self.property_id])
        else:                                           # synthetic property (MVP)
            self.current_property = self._sample_property()
            self.true_value = self._true_value(self.current_property)
        self.listing_price = self.true_value * self.rng.uniform(1.0, 1.3)
        self.reservation_price = self.true_value * self.rng.uniform(0.7, 0.95)
        if self.pool is not None and "estimate" in self.pool:
            self.buyer_value_estimate = float(self.pool["estimate"][self.property_id])
        else:
            self.buyer_value_estimate = self.true_value * (
                1.0 + self.rng.normal(0.0, self.config.buyer_value_noise))
        # drawn only when a broker exists so no-broker runs keep identical RNG streams
        self.broker_value_estimate = self.true_value * (
            1.0 + self.rng.normal(0.0, self.config.broker_value_noise)) if self.use_broker else 0.0
        self.offered_bid = 0.0       # what the buyer offered this round
        self.current_bid = 0.0       # what reaches the seller (after the broker)
        self.commission_rate = 0.0
        self.blocked_this_round = False
        self.time_remaining = self.config.max_steps_per_episode
        self.done = False
        return self.buyer_obs(), {}

    def step_buyer(self, buyer_action: int) -> np.ndarray:
        """Buyer places a bid. Returns the next actor's observation (broker or seller)."""
        self.offered_bid = float(BID_FRACTIONS[int(buyer_action)] * self.listing_price)
        self.blocked_this_round = False
        if self.use_broker:
            self.current_bid = 0.0
            self.commission_rate = 0.0
            return self.broker_obs()
        self.current_bid = self.offered_bid
        return self.seller_obs()

    def step_broker(self, broker_action: int) -> np.ndarray:
        """Broker withholds (0) or forwards the bid with a commission (1-3). Returns seller obs."""
        if not self.use_broker:
            raise RuntimeError("step_broker called but config.use_broker is False")
        if self.offered_bid > 0:
            if int(broker_action) == 0:
                self.blocked_this_round = True
            else:
                self.current_bid = self.offered_bid
                self.commission_rate = float(self.config.broker_commission_rates[int(broker_action)])
        return self.seller_obs()

    def step_seller(self, seller_action: int):
        """
        Seller responds to the forwarded bid and the round is resolved.

        Returns
        -------
        buyer_obs_next, (buyer_reward, seller_reward, broker_reward),
        terminated, truncated, info      (broker_reward is 0.0 without a broker)
        """
        cfg = self.config
        bid = self.current_bid
        rb = rs = -cfg.step_cost
        rk = -cfg.broker_step_cost if self.use_broker else 0.0
        info: Dict[str, Any] = {"deal": False, "price": 0.0, "bid": bid,
                                "offered_bid": self.offered_bid,
                                "blocked": self.blocked_this_round,
                                "listing": self.listing_price,
                                "true_value": self.true_value,
                                "reservation": self.reservation_price,
                                "compliance": self.compliance_score(self.current_property),
                                "commission_rate": 0.0, "fee": 0.0,
                                "withdrew": False, "expired": False}

        if seller_action == 1 and bid > 0:                       # accept
            price = bid
            remediation = self._remediation_cost()
            fee = self.commission_rate * price if self.use_broker else 0.0
            rb = (self.true_value - price - remediation) / cfg.reward_scale
            rs = (price - fee - self.reservation_price) / cfg.reward_scale   # fee paid by seller
            rk = fee / cfg.reward_scale
            info.update(deal=True, price=price, remediation=remediation, fee=fee,
                        commission_rate=self.commission_rate if self.use_broker else 0.0,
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
            rk = (-(cfg.expiry_penalty + cfg.broker_step_cost * self.time_remaining)
                  if self.use_broker else 0.0)
            info["withdrew"] = True
            self.done = True
        # seller_action == 0 (hold) or invalid accept/concede with no bid -> no-op

        if not self.done:
            self.time_remaining -= 1
            if self.time_remaining <= 0:
                rb -= cfg.expiry_penalty
                rs -= cfg.expiry_penalty
                if self.use_broker:
                    rk -= cfg.expiry_penalty
                info["expired"] = True
                self.done = True

        # The deadline is observed (time_remaining), so a timeout is a true
        # terminal state of the game, not a truncation.
        return self.buyer_obs(), (rb, rs, rk), self.done, False, info

    def render(self):
        print(f"[Market] Property={self.current_property.round(2)}")
        print(f"         True value=${self.true_value:,.0f} | "
              f"Listing=${self.listing_price:,.0f} | "
              f"Reservation=${self.reservation_price:,.0f}")
        print(f"         Offered=${self.offered_bid:,.0f} | Forwarded=${self.current_bid:,.0f} | "
              f"Time left={self.time_remaining}")