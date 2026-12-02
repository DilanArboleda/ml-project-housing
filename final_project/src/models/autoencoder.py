"""
W4 state encoder, reproduced inside the final project.

Autoencoder class and recipe are Luisa's W4 (standard AE: input -> 192 -> 128 -> latent, linear
latent and output, MSE, Adam 1e-3, batch 64, 30-50 epochs with early stopping on validation MSE).
The input is the W1-preprocessed vector (260 features) standardised with TRAIN statistics.

It writes `latent` (N, latent_dim) to the property pool: the code of every property, scaled to
unit variance per dimension (train statistics) so it can be appended to the agents' observations.

    python -m src.models.autoencoder --pool data/property_pool.npz
"""
from __future__ import annotations
import argparse
import copy
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

from src.models.common import load_partitions, standardizer


class Autoencoder(nn.Module):
    """Symmetric MLP autoencoder with a linear latent code and output (W4)."""

    def __init__(self, input_dim: int, latent_dim: int, hidden_dims=(192, 128)):
        super().__init__()
        first, second = hidden_dims
        self.input_dim, self.latent_dim, self.hidden_dims = int(input_dim), int(latent_dim), tuple(hidden_dims)
        self.encoder = nn.Sequential(nn.Linear(input_dim, first), nn.ReLU(),
                                     nn.Linear(first, second), nn.ReLU(), nn.Linear(second, latent_dim))
        self.decoder = nn.Sequential(nn.Linear(latent_dim, second), nn.ReLU(),
                                     nn.Linear(second, first), nn.ReLU(), nn.Linear(first, input_dim))
        enc = [m for m in self.encoder if isinstance(m, nn.Linear)]
        dec = [m for m in self.decoder if isinstance(m, nn.Linear)]
        for m in enc[:-1] + dec[:-1]:
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu"); nn.init.zeros_(m.bias)
        for m in (enc[-1], dec[-1]):
            nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)

    def encode(self, x):
        return self.encoder(x)

    def forward(self, x):
        return self.decoder(self.encoder(x))


def fit(csv, splits_path, latent_dim=64, seed=42, max_epochs=50, min_epochs=30, patience=10, batch=64):
    torch.manual_seed(seed); np.random.seed(seed)
    prep, _, (Xtr, _, _), (Xva, _, _) = load_partitions(csv, splits_path)
    in_mean, in_scale = standardizer(Xtr)
    s = lambda X: torch.from_numpy(((X - in_mean) / in_scale).astype(np.float32))
    Xtr_t, Xva_t = s(Xtr), s(Xva)
    model = Autoencoder(Xtr.shape[1], latent_dim)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    gen = torch.Generator().manual_seed(seed)
    best, best_state, best_ep, wait = float("inf"), None, 0, 0
    for ep in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr_t), generator=gen)
        for i in range(0, len(perm), batch):
            xb = Xtr_t[perm[i:i + batch]]
            opt.zero_grad(set_to_none=True)
            nn.functional.mse_loss(model(xb), xb).backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vmse = float(nn.functional.mse_loss(model(Xva_t), Xva_t))
        if vmse < best:
            best, best_ep, wait, best_state = vmse, ep, 0, copy.deepcopy(model.state_dict())
        elif ep >= min_epochs:
            wait += 1
        if ep >= min_epochs and wait >= patience:
            break
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        codes = model.encode(Xtr_t).numpy()
    meta = dict(input_mean=in_mean, input_scale=in_scale, latent_mean=codes.mean(0).astype(np.float32),
                latent_scale=np.where(codes.std(0) < 1e-6, 1.0, codes.std(0)).astype(np.float32),
                input_dim=int(Xtr.shape[1]), latent_dim=latent_dim, best_val_mse=best, best_epoch=best_ep)
    print(f"AE trained: val MSE (standardised) {best:.4f} at epoch {best_ep}; latent {latent_dim}")
    return model, meta


def encode(model, meta, X):
    """Unit-variance latent code of W1-processed rows X (N, 260)."""
    Xs = torch.from_numpy(((X - meta["input_mean"]) / meta["input_scale"]).astype(np.float32))
    with torch.no_grad():
        z = model.encode(Xs).numpy()
    return ((z - meta["latent_mean"]) / meta["latent_scale"]).astype(np.float32)


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = Autoencoder(ck["input_dim"], ck["latent_dim"])
    model.load_state_dict(ck["model_state_dict"]); model.eval()
    return model, ck


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/raw/AmesHousing.csv")
    ap.add_argument("--splits", default="data/splits.json")
    ap.add_argument("--pool", default="data/property_pool.npz")
    ap.add_argument("--ckpt", default="results/checkpoints/autoencoder.pt")
    ap.add_argument("--latent", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    model, meta = fit(a.csv, a.splits, a.latent, a.seed)
    d = dict(np.load(a.pool, allow_pickle=False))
    assert d["X"].shape[1] == meta["input_dim"]
    d["latent"] = encode(model, meta, d["X"])
    np.savez_compressed(a.pool, **d)
    Path(a.ckpt).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), **meta}, a.ckpt)
    print(f"Added 'latent' {d['latent'].shape} to {a.pool}; checkpoint -> {a.ckpt}")