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

    # --- Real properties (Ames) ---
    # pool_path "" keeps the synthetic properties of the MVP. With a pool, agents
    # TRAIN on pool_split='val' and are EVALUATED on 'test' (the W2 MLP was fitted
    # on the train split, so its estimates are honest only on unseen rows).
    pool_path: str = ""
    pool_split: str = "val"
    medical_price_multiplier: float = 3.0   # Ames houses -> medical properties ($160k median -> $480k)
    # With real properties the compliance gap is small (mean c = 0.72), so the synthetic-MVP
    # rate (0.3) made remediation ~$6k per deal: irrelevant. At 1.0 a property with c = 0.5
    # costs 20% of its value to bring up to standard (~$21k average over all deals, ~20% of the
    # joint surplus), so compliance genuinely shapes bids (W6).
    pool_remediation_rate: float = 1.0
    # False = ablation 'no W2': the buyer's estimate is the synthetic noisy one, not the MLP.
    use_mlp_estimate: bool = True
    # W4: append the autoencoder code of the property (latent_dim values) to every observation.
    use_latent: bool = False
    latent_dim: int = 64
    # W5: also train on WGAN-GP synthetic properties (split 'synth' of the pool). Evaluation
    # (pool_split='test') never includes them.
    use_synth: bool = False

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

    # --- Broker agent ---
    use_broker: bool = False                # False = buyer-seller only (no-broker ablation)
    # action 0 = withhold the bid; 1/2/3 = forward it and charge this fraction of
    # the deal price, paid by the SELLER out of its proceeds (index 0 is unused).
    # A higher fee lowers the seller's net, so it rejects more bids: that is the
    # broker's trade-off between fee and closing the deal.
    broker_action_dim: int = 4
    broker_commission_rates: Tuple[float, ...] = (0.0, 0.02, 0.04, 0.06)
    broker_step_cost: float = 0.002         # brokers carry much lower holding costs
    broker_value_noise: float = 0.05        # brokers value properties better than buyers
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
    # Cost of every round without a deal. With 0.005 the seller's Q(accept)-Q(hold)
    # was only ~8-15% of the surplus (waiting was almost free), so the DQN stayed
    # near-indifferent and accepted only 20-30% of acceptable bids.
    step_cost: float = 0.02
    expiry_penalty: float = 0.05            # no deal before the deadline
    compliance_remediation_rate: float = 0.30  # buyer cost = rate * gap * true_value

    # --- Paths ---
    results_dir: str = "results"
    checkpoint_dir: str = "results/checkpoints"
    log_dir: str = "logs"


CONFIG = MarketConfig()