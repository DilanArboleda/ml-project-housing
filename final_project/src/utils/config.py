"""
Central configuration for the Medical Real Estate Market Simulator.
All hyperparameters, paths, and constants live here.
"""
from dataclasses import dataclass, field
from typing import Tuple, List


@dataclass
class MarketConfig:
    # --- Market dynamics ---
    n_properties: int = 50                  # size of the (future) property pool
    max_steps_per_episode: int = 20         # negotiation rounds per episode
    initial_price_range: Tuple[float, float] = (100_000, 2_000_000)  # USD
    # Compliance score c = (feature[3] + 1) / 2 lives in [0, 1].
    # Below this threshold the buyer must pay a remediation cost.
    compliance_threshold: float = 0.7

    # --- Property features (8 dims, mirrors W6 tabular features) ---
    feature_dim: int = 8
    feature_names: List[str] = field(default_factory=lambda: [
        "size_sqft", "age_years", "location_score", "compliance_score",
        "medical_equipment_score", "zoning_score", "market_trend", "demand_index"
    ])

    # --- Private information ---
    # The buyer does not know the true value; it receives a noisy estimate
    # (relative std). Later this is replaced by the W2 MLP price predictor.
    buyer_value_noise: float = 0.10

    # --- Buyer agent ---
    buyer_action_dim: int = 4               # 0=pass, 1=low (65%L), 2=mid (75%L), 3=high (85%L)
    buyer_gamma: float = 0.95
    buyer_lr: float = 1e-3
    buyer_hidden: Tuple[int, ...] = (64, 64)

    # --- Seller agent ---
    seller_action_dim: int = 4              # 0=hold, 1=accept, 2=concede, 3=withdraw
    seller_gamma: float = 0.95
    seller_lr: float = 1e-3
    seller_hidden: Tuple[int, ...] = (64, 64)

    # --- Broker agent (added in Phase 2) ---
    broker_action_dim: int = 4              # 0=none, 1=low commission, 2=mid, 3=high
    broker_gamma: float = 0.95
    broker_lr: float = 1e-3
    broker_hidden: Tuple[int, ...] = (64, 64)

    # --- Training ---
    n_episodes: int = 2000
    batch_size: int = 64
    replay_buffer_size: int = 50_000
    target_update_freq: int = 100           # in gradient steps
    learn_every: int = 1                    # gradient step every N env rounds
    warmup_steps: int = 500                 # no learning before this many transitions
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay: float = 0.995            # per episode
    seed: int = 42

    # --- Rewards (all in units of reward_scale USD) ---
    reward_scale: float = 1_000_000.0       # 1 reward unit = 1M USD of surplus
    step_cost: float = 0.005                # cost of every round without a deal
    expiry_penalty: float = 0.05            # no deal before the deadline
    compliance_remediation_rate: float = 0.30  # buyer cost = rate * gap * true_value
    reward_broker_commission_weight: float = 1.0
    reward_broker_lost_client_penalty: float = -0.2

    # --- Paths ---
    results_dir: str = "results"
    checkpoint_dir: str = "results/checkpoints"
    log_dir: str = "logs"


CONFIG = MarketConfig()