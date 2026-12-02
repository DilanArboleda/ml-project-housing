"""
W2 price predictor, reproduced inside the final project.

HousingMLP and the training recipe are Luisa's W2 (experiment 2): 2 hidden layers (64, 32),
dropout 0.05, AdamW lr 1e-3, weight decay 1e-5, batch 32, MSE on the standardised log1p price,
ReduceLROnPlateau, early stopping on validation MAE (patience 30), gradient clipping 5.
It is retrained here (instead of loading her .pt) so the whole project runs from this repo with
the same W1 preprocessing (260 features) that builds the property pool.

It then writes `mlp_estimate` (USD) for every pool row, so the buyer's private value estimate
comes from a real model instead of synthetic noise.

    python -m src.models.price_model --csv data/raw/AmesHousing.csv \
        --splits data/splits.json --pool data/property_pool.npz
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.data.ames_preprocessing import AmesPreprocessor


class HousingMLP(nn.Module):
    """MLP for Ames price prediction (W2, Luisa). Output: standardised log1p(price)."""

    def __init__(self, input_dim: int, hidden_dims=(64, 32), dropout: float = 0.05):
        super().__init__()
        layers, prev = [], input_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.network = nn.Sequential(*layers)
        lin = [m for m in self.network if isinstance(m, nn.Linear)]
        for m in lin[:-1]:
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu"); nn.init.zeros_(m.bias)
        nn.init.xavier_uniform_(lin[-1].weight); nn.init.zeros_(lin[-1].bias)

    def forward(self, x):
        return self.network(x).squeeze(-1)


def to_dollars(pred_scaled, t_mean, t_scale):
    return np.expm1(np.clip(pred_scaled * t_scale + t_mean, -20.0, 20.0))


def fit(csv, splits_path, seed=42, epochs=250, batch=32, patience=30, verbose=True):
    torch.manual_seed(seed); np.random.seed(seed)
    df = pd.read_csv(csv)
    sp = json.load(open(splits_path))
    train_df = df.iloc[sp["train"]].reset_index(drop=True)
    val_df = df.iloc[sp["val"]].reset_index(drop=True)
    prep = AmesPreprocessor().fit(train_df)
    Xtr, ytr_log, _ = prep.transform(train_df, is_train=True)
    Xva, _, yva_raw = prep.transform(val_df, is_train=False)
    Xtr, Xva = Xtr.astype(np.float32), Xva.astype(np.float32)

    in_mean = Xtr.mean(0); in_scale = np.where(Xtr.std(0) < 1e-8, 1.0, Xtr.std(0)).astype(np.float32)
    t_mean, t_scale = float(ytr_log.mean()), float(ytr_log.std())
    std = lambda X: ((X - in_mean) / in_scale).astype(np.float32)
    Xtr_t = torch.from_numpy(std(Xtr)); ytr_t = torch.from_numpy(((ytr_log - t_mean) / t_scale).astype(np.float32))
    Xva_s = std(Xva)

    model = HousingMLP(Xtr.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=8, min_lr=1e-5)
    gen = torch.Generator().manual_seed(seed)
    best, best_state, wait, best_ep = float("inf"), None, 0, 0
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr_t), generator=gen)
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(Xtr_t[idx]), ytr_t[idx])
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
        model.eval()
        with torch.no_grad():
            pv = model(torch.from_numpy(Xva_s)).numpy()
        mae = float(np.mean(np.abs(to_dollars(pv, t_mean, t_scale) - yva_raw)))
        vloss = float(np.mean((pv - ((np.log1p(yva_raw) - t_mean) / t_scale)) ** 2))
        sched.step(vloss)
        if mae < best:
            best, best_ep, wait = mae, ep, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    if verbose:
        print(f"MLP trained: best val MAE ${best:,.0f} at epoch {best_ep} ({ep} epochs run)")
    model.load_state_dict(best_state); model.eval()
    return model, dict(input_mean=in_mean, input_scale=in_scale, t_mean=t_mean, t_scale=t_scale,
                       input_dim=int(Xtr.shape[1]), best_val_mae=best, best_epoch=best_ep,
                       feature_names=list(prep.feature_names))


def predict_dollars(model, meta, X):
    Xs = ((X - meta["input_mean"]) / meta["input_scale"]).astype(np.float32)
    with torch.no_grad():
        p = model(torch.from_numpy(Xs)).numpy()
    return to_dollars(p, meta["t_mean"], meta["t_scale"])


def add_estimates(pool_path, model, meta, out_ckpt):
    d = dict(np.load(pool_path, allow_pickle=False))
    assert d["X"].shape[1] == meta["input_dim"], "pool X and MLP input dimension differ"
    est = predict_dollars(model, meta, d["X"])
    d["mlp_estimate"] = est.astype(np.float64)
    np.savez_compressed(pool_path, **d)
    for s in ("val", "test"):
        m = d["split"] == s
        err = est[m] - d["price"][m]
        print(f"  {s:4s}: MAE ${np.abs(err).mean():,.0f} | median rel. error "
              f"{np.median(np.abs(err) / d['price'][m]):.1%} | relative error std {np.std(err / d['price'][m]):.3f}")
    Path(out_ckpt).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), **meta}, out_ckpt)
    print(f"Added 'mlp_estimate' to {pool_path}; checkpoint -> {out_ckpt}")


def load_price_model(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = HousingMLP(ck["input_dim"])
    model.load_state_dict(ck["model_state_dict"]); model.eval()
    return model, ck


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/raw/AmesHousing.csv")
    ap.add_argument("--splits", default="data/splits.json")
    ap.add_argument("--pool", default="data/property_pool.npz")
    ap.add_argument("--ckpt", default="results/checkpoints/price_mlp.pt")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    model, meta = fit(a.csv, a.splits, a.seed)
    add_estimates(a.pool, model, meta, a.ckpt)