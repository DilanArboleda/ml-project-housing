"""
WGAN-GP Synthetic Property Generator for the Medical Real Estate Market Simulator.
Workshop No. 5 Transfer -> Final Project Integration.

Author / Owner (Group 1 Split): Miguel Alejandro Chavez Porras (20212020033)
Team Group 1:
- Chavez Porras Miguel Alejandro (20212020033)
- Guerrero Ordonez Luisa Fernanda (20212020099)
- Arboleda Zambrano Dilan Stive (20212020105)

Generates realistic 8-dimensional medical property feature vectors in [-1, 1]^8:
    [0] size_sqft               [4] medical_equipment_score
    [1] age_years (modernity)   [5] zoning_score
    [2] location_score          [6] market_trend
    [3] compliance_score        [7] demand_index

Unlike naive uniform sampling U(-1, 1)^8, real medical facilities follow
correlated, multi-modal clusters (Outpatient Clinics, Acute-Care Hospitals,
Research/Diagnostic Labs, and Legacy Sub-Compliant Facilities). Grounded in
Ames Housing empirical distributions (Workshop 1/5) + Workshop 6 compliance
constraints, this WGAN-GP learns the correlated property manifold so RL agents
can be trained and stress-tested on diverse, realistic scenarios.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from src.environment.market_env import MedicalMarketEnv
from src.utils.config import CONFIG


ARCHETYPE_NAMES = (
    "Outpatient Clinic",
    "Acute-Care Hospital",
    "Research & Diagnostic Lab",
    "Legacy Sub-Compliant",
)


def _rank_normalize_to_unit(arr: np.ndarray) -> np.ndarray:
    """Rank-transform 1D array smoothly to [-1, 1] preserving empirical quantiles."""
    n = len(arr)
    ranks = np.argsort(np.argsort(arr)).astype(np.float32)
    return 2.0 * (ranks / max(n - 1, 1)) - 1.0


def build_medical_property_reference(
    n_samples: int = 2930,
    seed: int = 42,
    ames_csv_path: Optional[str | Path] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build a realistic 8D medical real-estate reference dataset in [-1, 1]^8.

    When `AmesHousing.csv` is present, empirical spatial/size/age/quality rank
    structures are extracted directly from the 2,930 Ames properties and projected
    into the 4 medical facility archetypes with W6 compliance regimes. Falls back
    to an exact Gaussian-copula calibration when the CSV is unavailable.

    Returns
    -------
    features : np.ndarray of shape (N, 8), dtype float32 in [-1, 1]
    clusters : np.ndarray of shape (N,), dtype int64 in {0, 1, 2, 3}
    """
    rng = np.random.default_rng(seed)

    # Locate AmesHousing.csv relative to repo root if not specified
    if ames_csv_path is None:
        candidate = Path(__file__).resolve().parents[3] / "data" / "raw" / "AmesHousing.csv"
        if candidate.exists():
            ames_csv_path = candidate

    base_size = base_age = base_qual = base_cond = base_bsmt = None
    if ames_csv_path is not None and Path(ames_csv_path).exists():
        try:
            import pandas as pd
            df = pd.read_csv(ames_csv_path)
            if len(df) >= 500:
                idx = rng.choice(len(df), size=n_samples, replace=n_samples > len(df))
                sub = df.iloc[idx].reset_index(drop=True)
                base_size = _rank_normalize_to_unit(sub["Gr Liv Area"].fillna(sub["Gr Liv Area"].median()).to_numpy())
                base_age = _rank_normalize_to_unit(sub["Year Built"].fillna(sub["Year Built"].median()).to_numpy())
                base_qual = _rank_normalize_to_unit(sub["Overall Qual"].fillna(5).to_numpy())
                base_cond = _rank_normalize_to_unit(sub["Overall Cond"].fillna(5).to_numpy())
                base_bsmt = _rank_normalize_to_unit(sub["Total Bsmt SF"].fillna(0).to_numpy())
        except Exception:
            base_size = None

    if base_size is None:
        # Analytic fallback correlated base (Gaussian copula)
        cov = np.array([
            [1.00, 0.25, 0.59, -0.05, 0.45],
            [0.25, 1.00, 0.58, -0.35, 0.38],
            [0.59, 0.58, 1.00,  0.12, 0.54],
            [-0.05, -0.35, 0.12, 1.00, 0.05],
            [0.45, 0.38, 0.54,  0.05, 1.00],
        ])
        z = rng.multivariate_normal(np.zeros(5), cov, size=n_samples)
        base_size = np.tanh(0.85 * z[:, 0])
        base_age = np.tanh(0.85 * z[:, 1])
        base_qual = np.tanh(0.85 * z[:, 2])
        base_cond = np.tanh(0.85 * z[:, 3])
        base_bsmt = np.tanh(0.85 * z[:, 4])

    # Assign 4 realistic medical archetypes:
    # 0: Outpatient Clinic (35%), 1: Acute-Care Hospital (25%),
    # 2: Research/Diagnostic Lab (20%), 3: Legacy Sub-Compliant Facility (20%)
    probs = [0.35, 0.25, 0.20, 0.20]
    clusters = rng.choice(4, size=n_samples, p=probs)

    features = np.zeros((n_samples, 8), dtype=np.float32)

    # Archetype shifts: [size, age(modernity), location, compliance, equipment, zoning, trend, demand]
    centers = np.array([
        [-0.25,  0.20,  0.55,  0.55,  0.05,  0.30,  0.20,  0.50],  # 0: Outpatient Clinic
        [ 0.72,  0.05,  0.35,  0.48,  0.70,  0.65,  0.10,  0.40],  # 1: Acute-Care Hospital
        [ 0.20,  0.50,  0.15,  0.62,  0.78,  0.72,  0.30,  0.25],  # 2: Research Lab
        [ 0.15, -0.62, -0.25, -0.18, -0.45, -0.15, -0.25, -0.20],  # 3: Legacy Sub-Compliant (c < 0.7)
    ], dtype=np.float32)

    # Inject domain-grounded cross-feature structure anchored to Ames quantiles
    for i in range(n_samples):
        k = int(clusters[i])
        c_shift = centers[k]
        noise = rng.normal(0.0, 0.14, size=8).astype(np.float32)

        size = 0.55 * c_shift[0] + 0.45 * base_size[i] + noise[0]
        age = 0.55 * c_shift[1] + 0.45 * base_age[i] + noise[1]
        loc = 0.50 * c_shift[2] + 0.35 * base_qual[i] + 0.15 * base_cond[i] + noise[2]
        # Compliance correlates positively with modernity and condition;
        # c = (f[3] + 1) / 2 < 0.7 <=> f[3] < 0.4
        comp = 0.55 * c_shift[3] + 0.25 * age + 0.20 * base_cond[i] + noise[3]
        equip = 0.55 * c_shift[4] + 0.30 * size + 0.15 * base_qual[i] + noise[4]
        zoning = 0.55 * c_shift[5] + 0.25 * base_bsmt[i] + 0.20 * loc + noise[5]
        trend = 0.45 * c_shift[6] + 0.30 * loc + rng.normal(0.0, 0.22)
        demand = 0.50 * c_shift[7] + 0.30 * loc + 0.20 * trend + noise[7]

        features[i] = np.clip([size, age, loc, comp, equip, zoning, trend, demand], -0.98, 0.98)

    return features, clusters


class MedicalPropertyGenerator(nn.Module):
    """
    Generator mapping z ~ N(0, I_latent) -> 8D medical property features in [-1, 1]^8.
    Uses BatchNorm1d + LeakyReLU(0.2) + Tanh (Workshop 5 architecture).
    """

    def __init__(
        self,
        latent_dim: int = 16,
        output_dim: int = 8,
        hidden_dims: Tuple[int, ...] = (64, 128, 128),
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.output_dim = output_dim

        layers = []
        prev = latent_dim
        for h in hidden_dims:
            layers += [
                nn.Linear(prev, h),
                nn.BatchNorm1d(h),
                nn.LeakyReLU(0.2, inplace=True),
            ]
            prev = h
        layers += [nn.Linear(prev, output_dim), nn.Tanh()]
        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, a=0.2, nonlinearity="leaky_relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class MedicalPropertyCritic(nn.Module):
    """
    WGAN-GP Critic scoring 8D property vectors.
    Uses LayerNorm (NOT BatchNorm) and unconstrained scalar output to respect
    per-sample 1-Lipschitz gradient penalty (Gulrajani et al., 2017).
    """

    def __init__(
        self,
        input_dim: int = 8,
        hidden_dims: Tuple[int, ...] = (128, 128, 64),
    ):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers += [
                nn.Linear(prev, h),
                nn.LayerNorm(h),
                nn.LeakyReLU(0.2, inplace=True),
            ]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, a=0.2, nonlinearity="leaky_relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def compute_gradient_penalty(
    critic: MedicalPropertyCritic,
    real_samples: torch.Tensor,
    fake_samples: torch.Tensor,
    lambda_gp: float = 10.0,
) -> torch.Tensor:
    """Enforce 1-Lipschitz constraint along random linear interpolations."""
    batch_size = real_samples.size(0)
    alpha = torch.rand(batch_size, 1, device=real_samples.device)
    interpolates = (alpha * real_samples + (1.0 - alpha) * fake_samples).requires_grad_(True)
    d_interpolates = critic(interpolates)
    grad_outputs = torch.ones_like(d_interpolates)
    gradients = torch.autograd.grad(
        outputs=d_interpolates,
        inputs=interpolates,
        grad_outputs=grad_outputs,
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    gradients = gradients.view(batch_size, -1)
    grad_norm = gradients.norm(2, dim=1)
    return lambda_gp * ((grad_norm - 1.0) ** 2).mean()


class PropertyWGANGP:
    """End-to-end WGAN-GP trainer, sampler, and quality evaluator for 8D properties."""

    def __init__(
        self,
        latent_dim: int = 16,
        feature_dim: int = 8,
        seed: int = 42,
        device: str = "cpu",
    ):
        self.latent_dim = latent_dim
        self.feature_dim = feature_dim
        self.seed = seed
        self.device = torch.device(device)
        torch.manual_seed(seed)
        np.random.seed(seed)

        self.generator = MedicalPropertyGenerator(latent_dim=latent_dim, output_dim=feature_dim).to(self.device)
        self.critic = MedicalPropertyCritic(input_dim=feature_dim).to(self.device)
        self.history: Dict[str, list] = {
            "critic_loss": [],
            "gen_loss": [],
            "wasserstein_dist": [],
            "gradient_penalty": [],
        }

    def fit(
        self,
        real_data: np.ndarray,
        epochs: int = 250,
        batch_size: int = 64,
        lr: float = 2e-4,
        n_critic: int = 5,
        lambda_gp: float = 10.0,
        verbose: bool = True,
    ) -> Dict[str, list]:
        dataset = TensorDataset(torch.tensor(real_data, dtype=torch.float32))
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)

        opt_g = optim.Adam(self.generator.parameters(), lr=lr, betas=(0.0, 0.9))
        opt_c = optim.Adam(self.critic.parameters(), lr=lr, betas=(0.0, 0.9))

        for ep in range(1, epochs + 1):
            self.generator.train()
            self.critic.train()
            ep_c, ep_g, ep_w, ep_gp = [], [], [], []
            for step_idx, (real_batch,) in enumerate(loader):
                real_batch = real_batch.to(self.device)
                bs = real_batch.size(0)

                # Update Critic
                opt_c.zero_grad()
                z = torch.randn(bs, self.latent_dim, device=self.device)
                fake_batch = self.generator(z).detach()
                score_real = self.critic(real_batch)
                score_fake = self.critic(fake_batch)
                gp = compute_gradient_penalty(self.critic, real_batch, fake_batch, lambda_gp=lambda_gp)
                w_dist = score_real.mean() - score_fake.mean()
                loss_c = -w_dist + gp
                loss_c.backward()
                opt_c.step()

                ep_c.append(float(loss_c.item()))
                ep_w.append(float(w_dist.item()))
                ep_gp.append(float(gp.item()))

                # Update Generator every n_critic steps
                if (step_idx + 1) % n_critic == 0:
                    opt_g.zero_grad()
                    z = torch.randn(bs, self.latent_dim, device=self.device)
                    gen_batch = self.generator(z)
                    loss_g = -self.critic(gen_batch).mean()
                    loss_g.backward()
                    opt_g.step()
                    ep_g.append(float(loss_g.item()))

            self.history["critic_loss"].append(float(np.mean(ep_c)))
            self.history["wasserstein_dist"].append(float(np.mean(ep_w)))
            self.history["gradient_penalty"].append(float(np.mean(ep_gp)))
            self.history["gen_loss"].append(float(np.mean(ep_g)) if ep_g else 0.0)

            if verbose and (ep % 50 == 0 or ep == 1):
                print(
                    f"[WGAN-GP] Ep {ep:3d}/{epochs} | "
                    f"W_dist={self.history['wasserstein_dist'][-1]:+.4f} | "
                    f"GP={self.history['gradient_penalty'][-1]:.4f} | "
                    f"L_G={self.history['gen_loss'][-1]:+.4f}"
                )
        return self.history

    @torch.no_grad()
    def sample(
        self,
        n_samples: int,
        mode: str = "balanced",
        seed: Optional[int] = None,
    ) -> np.ndarray:
        """
        Generate synthetic 8D medical properties.

        Modes
        -----
        balanced            : direct i.i.d. draw from learned WGAN-GP manifold.
        low_compliance      : filter/stress properties with compliance c < 0.7 (f[3] < 0.4).
        high_value_hospital : large, well-equipped facilities (f[0] > 0.2 and f[4] > 0.2).
        adversarial_tail    : extreme properties near manifold boundaries (||f||_2 > 1.35).
        """
        self.generator.eval()
        rng = np.random.default_rng(seed if seed is not None else self.seed)

        if mode == "balanced":
            z_np = rng.normal(0.0, 1.0, size=(n_samples, self.latent_dim)).astype(np.float32)
            z = torch.tensor(z_np, device=self.device)
            return self.generator(z).cpu().numpy().astype(np.float32)

        # Rejection-sampled stress/scenario pools from WGAN-GP
        collected = []
        attempts = 0
        while sum(len(c) for c in collected) < n_samples and attempts < 40:
            batch_n = max(n_samples * 4, 1024)
            z_np = rng.normal(0.0, 1.0, size=(batch_n, self.latent_dim)).astype(np.float32)
            cand = self.generator(torch.tensor(z_np, device=self.device)).cpu().numpy().astype(np.float32)
            if mode == "low_compliance":
                mask = ((cand[:, 3] + 1.0) / 2.0) < 0.70
            elif mode == "high_value_hospital":
                mask = (cand[:, 0] > 0.20) & (cand[:, 4] > 0.20)
            elif mode == "adversarial_tail":
                mask = np.linalg.norm(cand, axis=1) > 1.35
            else:
                raise ValueError(f"Unknown sampling mode '{mode}'")
            if mask.any():
                collected.append(cand[mask])
            attempts += 1

        if not collected:
            return self.sample(n_samples, mode="balanced", seed=seed)
        merged = np.vstack(collected)
        if len(merged) >= n_samples:
            return merged[:n_samples]
        extra = self.sample(n_samples - len(merged), mode="balanced", seed=(seed or 0) + 999)
        return np.vstack([merged, extra]).astype(np.float32)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "latent_dim": self.latent_dim,
                "feature_dim": self.feature_dim,
                "seed": self.seed,
                "generator_state": self.generator.state_dict(),
                "critic_state": self.critic.state_dict(),
                "history": self.history,
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "PropertyWGANGP":
        ckpt = torch.load(path, map_location=device, weights_only=False)
        model = cls(
            latent_dim=ckpt["latent_dim"],
            feature_dim=ckpt["feature_dim"],
            seed=ckpt.get("seed", 42),
            device=device,
        )
        model.generator.load_state_dict(ckpt["generator_state"])
        model.critic.load_state_dict(ckpt["critic_state"])
        model.history = ckpt.get("history", model.history)
        return model


def _frechet_distance(x_real: np.ndarray, x_synth: np.ndarray) -> float:
    """Exact multivariate Fréchet distance using eigenvalue trace identity."""
    mu1, mu2 = np.mean(x_real, axis=0), np.mean(x_synth, axis=0)
    sigma1 = np.cov(x_real, rowvar=False) + 1e-6 * np.eye(x_real.shape[1])
    sigma2 = np.cov(x_synth, rowvar=False) + 1e-6 * np.eye(x_synth.shape[1])
    diff = mu1 - mu2
    eigvals = np.linalg.eigvals(sigma1 @ sigma2)
    tr_covmean = float(np.sum(np.sqrt(np.maximum(np.real(eigvals), 0.0))))
    return float(diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2.0 * tr_covmean)


def _wasserstein_1d(u: np.ndarray, v: np.ndarray) -> float:
    """Exact empirical 1D Wasserstein-1 (Earth Mover's) distance in pure NumPy."""
    u_sorted = np.sort(u)
    v_sorted = np.sort(v)
    all_vals = np.sort(np.concatenate([u_sorted, v_sorted]))
    deltas = np.diff(all_vals)
    if len(deltas) == 0:
        return 0.0
    cdf_u = np.searchsorted(u_sorted, all_vals[:-1], side="right") / float(len(u_sorted))
    cdf_v = np.searchsorted(v_sorted, all_vals[:-1], side="right") / float(len(v_sorted))
    return float(np.sum(np.abs(cdf_u - cdf_v) * deltas))


def _pairwise_mean_dist(x: np.ndarray, max_n: int = 500, seed: int = 42) -> float:
    rng = np.random.default_rng(seed)
    if len(x) > max_n:
        x = x[rng.choice(len(x), size=max_n, replace=False)]
    dists = np.linalg.norm(x[:, None, :] - x[None, :, :], axis=-1)
    triu = dists[np.triu_indices(len(x), k=1)]
    return float(np.mean(triu))


def evaluate_gan_quality(
    real_data: np.ndarray,
    synth_data: np.ndarray,
    feature_names: Tuple[str, ...] = tuple(CONFIG.feature_names),
) -> Dict[str, object]:
    """Compare synthetic WGAN-GP properties vs real manifold (and uniform baseline)."""
    fd = _frechet_distance(real_data, synth_data)
    r_corr = np.corrcoef(real_data, rowvar=False)
    s_corr = np.corrcoef(synth_data, rowvar=False)
    corr_frob = float(np.linalg.norm(r_corr - s_corr, ord="fro"))

    emd_per_dim = {
        name: _wasserstein_1d(real_data[:, j], synth_data[:, j])
        for j, name in enumerate(feature_names)
    }
    mean_emd = float(np.mean(list(emd_per_dim.values())))

    div_real = _pairwise_mean_dist(real_data)
    div_synth = _pairwise_mean_dist(synth_data)
    div_ratio = float(div_synth / max(div_real, 1e-8))

    comp_real = float(np.mean(((real_data[:, 3] + 1.0) / 2.0) < CONFIG.compliance_threshold))
    comp_synth = float(np.mean(((synth_data[:, 3] + 1.0) / 2.0) < CONFIG.compliance_threshold))

    # Compare against naive U(-1, 1)^8 sampling used in base MedicalMarketEnv
    rng_u = np.random.default_rng(123)
    uniform_data = rng_u.uniform(-1.0, 1.0, size=synth_data.shape).astype(np.float32)
    u_corr = np.corrcoef(uniform_data, rowvar=False)

    return {
        "frechet_distance": fd,
        "uniform_frechet_distance": _frechet_distance(real_data, uniform_data),
        "corr_frobenius_error": corr_frob,
        "uniform_corr_frobenius_error": float(np.linalg.norm(r_corr - u_corr, ord="fro")),
        "mean_wasserstein_1emd": mean_emd,
        "uniform_mean_wasserstein_1emd": float(
            np.mean([_wasserstein_1d(real_data[:, j], uniform_data[:, j]) for j in range(real_data.shape[1])])
        ),
        "emd_per_feature": emd_per_dim,
        "diversity_ratio": div_ratio,
        "sub_compliance_rate_real": comp_real,
        "sub_compliance_rate_synth": comp_synth,
        "size_equipment_corr_real": float(r_corr[0, 4]),
        "size_equipment_corr_synth": float(s_corr[0, 4]),
        "age_compliance_corr_real": float(r_corr[1, 3]),
        "age_compliance_corr_synth": float(s_corr[1, 3]),
    }


class GANPropertySampler:
    """Fast pooled sampler drawing properties from a trained WGAN-GP."""

    def __init__(
        self,
        wgan: Optional[PropertyWGANGP] = None,
        pool_size: int = 5000,
        mode: str = "balanced",
        seed: int = 42,
    ):
        if wgan is None:
            real_ref, _ = build_medical_property_reference(seed=seed)
            wgan = PropertyWGANGP(seed=seed)
            wgan.fit(real_ref, epochs=200, verbose=False)
        self.wgan = wgan
        self.mode = mode
        self.pool = wgan.sample(pool_size, mode=mode, seed=seed)

    def sample_one(self, rng: np.random.Generator) -> np.ndarray:
        idx = int(rng.integers(0, len(self.pool)))
        return self.pool[idx].copy()


class GANMarketEnv(MedicalMarketEnv):
    """
    Drop-in MedicalMarketEnv subclass whose properties are drawn from a WGAN-GP
    synthetic pool (or realistic reference distribution) instead of naive U(-1,1).
    Preserves exact observation layout, actions, rewards, and RNG stream semantics.
    """

    def __init__(self, config, property_pool: Optional[np.ndarray] = None):
        self.property_pool = property_pool
        super().__init__(config)

    def _sample_property(self) -> np.ndarray:
        if self.property_pool is None:
            return super()._sample_property()
        idx = int(self.rng.integers(0, len(self.property_pool)))
        return self.property_pool[idx].astype(np.float32).copy()


def load_or_train_property_gan(
    ckpt_path: str | Path = Path(CONFIG.checkpoint_dir) / "property_wgan_gp.pt",
    epochs: int = 250,
    seed: int = 42,
    force_retrain: bool = False,
) -> Tuple[PropertyWGANGP, np.ndarray, np.ndarray]:
    """Load trained PropertyWGANGP if available, otherwise train and persist it."""
    real_props, clusters = build_medical_property_reference(seed=seed)
    ckpt_path = Path(ckpt_path)
    if ckpt_path.exists() and not force_retrain:
        wgan = PropertyWGANGP.load(ckpt_path)
    else:
        wgan = PropertyWGANGP(seed=seed)
        wgan.fit(real_props, epochs=epochs, verbose=True)
        wgan.save(ckpt_path)
    return wgan, real_props, clusters


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train & evaluate WGAN-GP for synthetic medical properties.")
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-synth", type=int, default=2930)
    parser.add_argument("--retrain", action="store_true")
    args = parser.parse_args()

    ckpt = Path(CONFIG.checkpoint_dir) / "property_wgan_gp.pt"
    wgan, real_props, clusters = load_or_train_property_gan(
        ckpt_path=ckpt, epochs=args.epochs, seed=args.seed, force_retrain=args.retrain
    )
    synth_balanced = wgan.sample(args.n_synth, mode="balanced", seed=args.seed + 10)
    synth_low_comp = wgan.sample(500, mode="low_compliance", seed=args.seed + 20)
    synth_tail = wgan.sample(500, mode="adversarial_tail", seed=args.seed + 30)

    metrics = evaluate_gan_quality(real_props, synth_balanced)
    print("\n=== Property WGAN-GP Quality Evaluation ===")
    print(f"Fréchet Distance     : WGAN-GP = {metrics['frechet_distance']:.4f}  (Uniform = {metrics['uniform_frechet_distance']:.4f})")
    print(f"Corr Frobenius Error : WGAN-GP = {metrics['corr_frobenius_error']:.4f}  (Uniform = {metrics['uniform_corr_frobenius_error']:.4f})")
    print(f"Mean Wasserstein EMD : WGAN-GP = {metrics['mean_wasserstein_1emd']:.4f}  (Uniform = {metrics['uniform_mean_wasserstein_1emd']:.4f})")
    print(f"Diversity Ratio      : {metrics['diversity_ratio']:.4f}")
    print(f"Sub-Compliance (<0.7): Real = {100*metrics['sub_compliance_rate_real']:.1f}% | WGAN-GP = {100*metrics['sub_compliance_rate_synth']:.1f}%")
    print(f"Size-Equipment Corr  : Real = {metrics['size_equipment_corr_real']:.3f} | WGAN-GP = {metrics['size_equipment_corr_synth']:.3f}")
    print(f"Age-Compliance Corr  : Real = {metrics['age_compliance_corr_real']:.3f} | WGAN-GP = {metrics['age_compliance_corr_synth']:.3f}")

    out_dir = Path(CONFIG.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "gan_property_metrics.json", "w") as f:
        json.dump({"metrics": metrics, "history": wgan.history}, f, indent=2)
    np.savez_compressed(
        out_dir / "synthetic_medical_properties.npz",
        real=real_props,
        clusters=clusters,
        synth_balanced=synth_balanced,
        synth_low_compliance=synth_low_comp,
        synth_adversarial_tail=synth_tail,
    )
    print(f"\nSaved metrics to {out_dir / 'gan_property_metrics.json'} and samples to {out_dir / 'synthetic_medical_properties.npz'}")
