"""
W5 synthetic properties, reproduced inside the final project.

TabularGenerator / TabularCritic / gradient penalty and the WGAN-GP recipe are Miguel's W5
(z=64 -> 128 -> 256 -> 256 -> 261 with Tanh; critic with LayerNorm; Adam(2e-4, betas 0/0.9),
n_critic 5, lambda_gp 10, 150 epochs, batch 64). The data are [W1 features (260), log price]
min-max scaled to [-1, 1] with TRAIN statistics.

Differences from W5: the generator saved is the one of the LAST epoch (W5 stored
`generator.state_dict()` by reference, so its "best" checkpoint was in fact the final weights).

The generated rows become pool rows with split='synth'. For each one we need everything the
environment reads from a real row:
    price        expm1(generated log price), clipped to the real train range
    features     the 8 environment features, predicted from the 260 generated columns with a ridge
                 regression fitted on REAL train rows (the env features are functions of raw Ames
                 columns that the GAN does not output directly), compliance included
    mlp_estimate W2 MLP prediction on the generated vector
    latent       W4 code of the generated vector
Real pool rows are never modified. Evaluation never uses 'synth' rows.

    python -m src.models.gan --pool data/property_pool.npz --n-synth 2000
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge
from sklearn.preprocessing import MinMaxScaler

from src.data.build_property_pool import raw_env_features, to_unit_range, ENV_FEATURES
from src.models.common import load_partitions
from src.models import autoencoder as ae_mod
from src.models import price_model as pm_mod


class TabularGenerator(nn.Module):
    def __init__(self, latent_dim=64, output_dim=261, hidden_dims=(128, 256, 256)):
        super().__init__()
        layers, prev = [], latent_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.LeakyReLU(0.2)]
            prev = h
        layers += [nn.Linear(prev, output_dim), nn.Tanh()]
        self.model = nn.Sequential(*layers)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, a=0.2, nonlinearity="leaky_relu"); nn.init.zeros_(m.bias)

    def forward(self, z):
        return self.model(z)


class TabularCritic(nn.Module):
    def __init__(self, input_dim=261, hidden_dims=(256, 128, 64)):
        super().__init__()
        layers, prev = [], input_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.LayerNorm(h), nn.LeakyReLU(0.2)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.model = nn.Sequential(*layers)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, a=0.2, nonlinearity="leaky_relu"); nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.model(x).squeeze(-1)


def gradient_penalty(critic, real, fake):
    alpha = torch.rand(real.size(0), 1)
    x_hat = (alpha * real + (1 - alpha) * fake).requires_grad_(True)
    grad = torch.autograd.grad(critic(x_hat).sum(), x_hat, create_graph=True)[0]
    return ((grad.norm(2, dim=1) - 1.0) ** 2).mean()


def train_wgan_gp(data_norm, latent_dim=64, epochs=150, batch=64, lr=2e-4, n_critic=5, lam=10.0, seed=42):
    torch.manual_seed(seed); np.random.seed(seed)
    dim = data_norm.shape[1]
    gen, critic = TabularGenerator(latent_dim, dim), TabularCritic(dim)
    og = torch.optim.Adam(gen.parameters(), lr=lr, betas=(0.0, 0.9))
    oc = torch.optim.Adam(critic.parameters(), lr=lr, betas=(0.0, 0.9))
    data = torch.from_numpy(data_norm)
    rng = torch.Generator().manual_seed(seed)
    n_full = (len(data) // batch) * batch
    history = {"epoch": [], "wasserstein_distance": [], "gp": []}
    for ep in range(1, epochs + 1):
        perm = torch.randperm(len(data), generator=rng)[:n_full].view(-1, batch)
        wd, gps, i = [], [], 0
        while i < len(perm):
            for _ in range(n_critic):
                if i >= len(perm):
                    break
                real = data[perm[i]]; i += 1
                fake = gen(torch.randn(batch, latent_dim)).detach()
                gp = gradient_penalty(critic, real, fake)
                loss = critic(fake).mean() - critic(real).mean() + lam * gp
                oc.zero_grad(); loss.backward(); oc.step()
                wd.append(float(critic(real).mean() - critic(fake).mean())); gps.append(float(gp))
            og.zero_grad()
            (-critic(gen(torch.randn(batch, latent_dim))).mean()).backward(); og.step()
        history["epoch"].append(ep); history["wasserstein_distance"].append(float(np.mean(wd)))
        history["gp"].append(float(np.mean(gps)))
        if ep == 1 or ep % 25 == 0 or ep == epochs:
            print(f"[WGAN-GP] epoch {ep:3d}/{epochs}  W-dist {np.mean(wd):.4f}  GP {np.mean(gps):.4f}")
    gen.eval()
    return gen, history


def main(a):
    prep, train_df, (Xtr, ytr_log, ytr_raw), _ = load_partitions(a.csv, a.splits)
    data = np.hstack([Xtr, ytr_log[:, None].astype(np.float32)])
    scaler = MinMaxScaler(feature_range=(-1.0, 1.0))
    data_norm = scaler.fit_transform(data).astype(np.float32)
    print(f"Training WGAN-GP on {data_norm.shape} (260 features + log price)")
    gen, hist = train_wgan_gp(data_norm, epochs=a.epochs, seed=a.seed)
    Path(a.ckpt).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"generator": gen.state_dict(), "latent_dim": 64, "output_dim": data_norm.shape[1],
                "scaler_min": scaler.min_, "scaler_scale": scaler.scale_, "history": hist}, a.ckpt)

    g = torch.Generator().manual_seed(a.seed + 1)
    with torch.no_grad():
        fake = gen(torch.randn(a.n_synth, 64, generator=g)).numpy()
    raw = scaler.inverse_transform(fake)
    X_syn, ylog_syn = raw[:, :-1].astype(np.float32), raw[:, -1]
    price = np.clip(np.expm1(np.clip(ylog_syn, 0.0, 15.0)), ytr_raw.min(), ytr_raw.max())

    # 8 env features from the generated 260 columns: ridge fitted on REAL train rows
    raw_train = raw_env_features(train_df, train_df)
    mask = ~((train_df["Gr Liv Area"] > 4000) & (train_df["SalePrice"] < 300000)).to_numpy()  # rows kept in Xtr
    f_train = to_unit_range(raw_train, raw_train)
    ci = ENV_FEATURES.index("compliance")
    f_train[:, ci] = 2.0 * raw_train[:, ci] - 1.0
    ridge = Ridge(alpha=1.0).fit(Xtr, f_train[mask])
    feats = np.clip(ridge.predict(X_syn), -1.0, 1.0).astype(np.float32)
    r2 = ridge.score(Xtr, f_train[mask])
    print(f"ridge X -> 8 env features: train R^2 {r2:.3f}")

    mlp, mlp_meta = pm_mod.load_price_model(a.mlp)
    ae, ae_meta = ae_mod.load(a.ae)
    est = pm_mod.predict_dollars(mlp, mlp_meta, X_syn)
    lat = ae_mod.encode(ae, ae_meta, X_syn)

    d = dict(np.load(a.pool, allow_pickle=False))
    keep = d["split"] != "synth"                                  # idempotent: drop old synth rows
    d = {k: (v[keep] if getattr(v, "shape", ()) and len(v) == len(keep) else v) for k, v in d.items()}
    n = len(price)
    cat = lambda k, new: np.concatenate([d[k], new.astype(d[k].dtype)])
    d["features"] = cat("features", feats)
    d["compliance"] = cat("compliance", (feats[:, ci] + 1.0) / 2.0)
    d["price"] = cat("price", price)
    d["X"] = cat("X", X_syn)
    d["split"] = np.concatenate([d["split"], np.array(["synth"] * n)])
    d["ames_row"] = cat("ames_row", -np.ones(n, dtype=d["ames_row"].dtype))
    d["mlp_estimate"] = cat("mlp_estimate", est)
    d["latent"] = cat("latent", lat)
    np.savez_compressed(a.pool, **d)
    real = d["split"] == "val"
    print(f"Added {n} synthetic rows to {a.pool}")
    print(f"  price   real(val) median ${np.median(d['price'][real]):,.0f}  synth median ${np.median(price):,.0f}")
    print(f"  compliant (c>=0.7)  real {np.mean(d['compliance'][real] >= 0.7):.0%}  synth {np.mean(d['compliance'][-n:] >= 0.7):.0%}")
    print(f"  MLP relative error on synth rows (vs generated price): "
          f"{np.median(np.abs(est - price) / price):.1%} median")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/raw/AmesHousing.csv")
    ap.add_argument("--splits", default="data/splits.json")
    ap.add_argument("--pool", default="data/property_pool.npz")
    ap.add_argument("--mlp", default="results/checkpoints/price_mlp.pt")
    ap.add_argument("--ae", default="results/checkpoints/autoencoder.pt")
    ap.add_argument("--ckpt", default="results/checkpoints/wgan_gp.pt")
    ap.add_argument("--n-synth", type=int, default=2000)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--seed", type=int, default=42)
    main(ap.parse_args())