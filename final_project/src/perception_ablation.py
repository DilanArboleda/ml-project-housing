"""Buyer valuation masking for a controlled W2 observation ablation."""
from src.environment.market_env import MedicalMarketEnv


class MaskedBuyerMarketEnv(MedicalMarketEnv):
    """Preserve dynamics and RNG draws, but hide buyer valuation channels."""

    def buyer_obs(self):
        obs = super().buyer_obs().copy()
        if obs.shape != (14,):
            raise ValueError("Buyer valuation ablation requires the 14-feature base observation")
        obs[11:14] = 0.0
        return obs


def make_environment(config, mode):
    if not config.pool_path or not config.use_mlp_estimate or config.use_latent or config.use_synth:
        raise ValueError("Supplementary experiments require real Ames properties, MLP enabled, no AE/GAN")
    if mode not in ("mlp", "masked"):
        raise ValueError(f"Unknown perception mode: {mode}")
    cls = MedicalMarketEnv if mode == "mlp" else MaskedBuyerMarketEnv
    env = cls(config)
    if env.obs_dim != 14 or "estimate" not in env.pool:
        raise ValueError("Expected an enriched real-property pool with MLP estimates")
    return env
