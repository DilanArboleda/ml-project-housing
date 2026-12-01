"""
Central configuration for the Medical Real Estate Market Simulator.
All hyperparameters, paths, and constants live here.
"""
from dataclasses import dataclass, field
from typing import Tuple, List

@dataclass
class MarketConfig:
    # --- Market dynamics ---
    n_properties: int = 50                  # number of properties in the market
    max_steps_per_episode: int = 20         # negotiation rounds per episode
    initial_price_range: Tuple[float, float] = (100_000, 2_000_000)  # USD
    compliance_threshold: float = 0.7       # min compliance score to buy

    # --- Property features (8 dims, mirrors W6 tabular features) ---
    feature_dim: int = 8
    feature_names: List[str] = field(default_factory=lambda: [
        "size_sqft", "age_years", "location_score", "compliance_score",
        "medical_equipment_score", "zoning_score", "market_trend", "demand_index"
    ])

    # --- Buyer agent ---
    buyer_action_dim: int = 4               # 0=no bid, 1=low, 2=mid, 3=high
    buyer_gamma: float = 0.95
    buyer_lr: float = 1e-3
    buyer_hidden: Tuple[int, ...] = (64, 64)

    # --- Seller agent ---
    seller_action_dim: int = 4              # 0=no sell, 1=accept, 2=counter, 3=withdraw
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
    target_update_freq: int = 100
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay: float = 0.995
    seed: int = 42

    # --- Rewards ---
    reward_buyer_profit_weight: float = 1.0
    reward_buyer_compliance_penalty: float = -0.5
    reward_seller_profit_weight: float = 1.0
    reward_seller_unsold_penalty: float = -0.1
    reward_broker_commission_weight: float = 1.0
    reward_broker_lost_client_penalty: float = -0.2

    # --- Paths ---
    results_dir: str = "results"
    checkpoint_dir: str = "results/checkpoints"
    log_dir: str = "logs"

CONFIG = MarketConfig()