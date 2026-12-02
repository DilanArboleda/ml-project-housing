"""
Build the property pool used by the market environment from the real Ames data.

For every validation and test row it stores
    features  (N, 8)    the 8 interpretable env features in [-1, 1], derived from raw Ames columns
    compliance(N,)      synthetic regulatory compliance score in [0, 1] (Ames has none)
    price     (N,)      SalePrice in USD (the env multiplies by config.medical_price_multiplier)
    X         (N, d)    the W1-preprocessed feature matrix (input of the W2 MLP / W4 autoencoder)
    split     (N,)      'val' or 'test'   (agents TRAIN on 'val' and are EVALUATED on 'test':
                        the W2 MLP was fitted on the train split, so its predictions are only
                        an honest "noisy estimate" on rows it has not seen)
Later steps add `mlp_estimate` (W2 prediction in USD) and `latent` (W4 code).

All scaling statistics come from the TRAIN split only (no leakage).

    python -m src.data.build_property_pool \
        --csv data/raw/AmesHousing.csv --splits data/splits.json --out data/property_pool.npz
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

from src.data.ames_preprocessing import AmesPreprocessor, QUAL_MAP

ENV_FEATURES = ["size", "age", "location", "compliance", "equipment", "zoning", "trend", "demand"]
ZONING_ORDER = {"A (agr)": 0, "I (all)": 0, "C (all)": 1, "RM": 2, "RH": 3, "RL": 4, "FV": 5}
COMPLIANCE_SEED = 2026


def synthetic_compliance(df: pd.DataFrame, seed: int = COMPLIANCE_SEED) -> np.ndarray:
    """
    Regulatory compliance score c in [0, 1]. Ames has no such column, so it is generated
    from physical condition (quality, condition, years since remodelling) plus noise.
    Noise is drawn for the whole dataset in row order, so a row always gets the same value.
    """
    noise = np.random.default_rng(seed).normal(0.0, 0.07, size=len(df))
    remod_age = (df["Yr Sold"] - df["Year Remod/Add"]).clip(lower=0).to_numpy()
    c = (0.70
         + 0.06 * (df["Overall Qual"].to_numpy() - 6)
         + 0.04 * (df["Overall Cond"].to_numpy() - 5)
         - 0.004 * (remod_age - 20)
         + noise)
    return np.clip(c, 0.0, 1.0)


def raw_env_features(df: pd.DataFrame, train_df: pd.DataFrame) -> np.ndarray:
    """Un-scaled values of the 8 env features (columns of the returned array)."""
    nbhd_price = train_df.groupby("Neighborhood")["SalePrice"].median()
    nbhd_count = train_df.groupby("Neighborhood")["SalePrice"].count()
    qual = lambda col: df[col].fillna("None").map(QUAL_MAP).fillna(0).to_numpy(dtype=float)
    cols = {
        "size": (df["Gr Liv Area"] + df["Total Bsmt SF"].fillna(0)).to_numpy(dtype=float),
        "age": (df["Yr Sold"] - df["Year Built"]).clip(lower=0).to_numpy(dtype=float),
        "location": df["Neighborhood"].map(nbhd_price).fillna(nbhd_price.median()).to_numpy(dtype=float),
        "compliance": synthetic_compliance(df),
        "equipment": (qual("Kitchen Qual") + qual("Heating QC")
                      + 3.0 * (df["Central Air"] == "Y").to_numpy(dtype=float)
                      + df["Fireplaces"].clip(upper=2).to_numpy(dtype=float)),
        "zoning": df["MS Zoning"].map(ZONING_ORDER).fillna(4).to_numpy(dtype=float),
        "trend": ((df["Yr Sold"] - 2006) * 12 + df["Mo Sold"]).to_numpy(dtype=float),
        "demand": df["Neighborhood"].map(nbhd_count).fillna(nbhd_count.median()).to_numpy(dtype=float),
    }
    return np.column_stack([cols[k] for k in ENV_FEATURES])


def to_unit_range(x: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Map to [-1, 1] with the 5th-95th percentile of the TRAIN reference, then clip."""
    lo, hi = np.percentile(ref, 5, axis=0), np.percentile(ref, 95, axis=0)
    return np.clip(2.0 * (x - lo) / np.maximum(hi - lo, 1e-9) - 1.0, -1.0, 1.0)


def build(csv_path, splits_path, out_path):
    df = pd.read_csv(csv_path)
    with open(splits_path) as f:
        splits = json.load(f)
    train_df = df.iloc[splits["train"]].reset_index(drop=True)

    # W1 preprocessing, fitted on train only
    prep = AmesPreprocessor().fit(train_df)

    rows, split_labels = [], []
    for name in ("val", "test"):
        rows += list(splits[name])
        split_labels += [name] * len(splits[name])
    pool_df = df.iloc[rows].reset_index(drop=True)

    X = prep.transform(pool_df, is_train=False)[0].astype(np.float32)   # (X, y_log, y_raw)
    raw_train = raw_env_features(train_df, train_df)
    # compliance is already in [0, 1] -> map directly; the others use train percentiles
    raw_pool = raw_env_features(pool_df, train_df)
    features = to_unit_range(raw_pool, raw_train)
    ci = ENV_FEATURES.index("compliance")
    features[:, ci] = 2.0 * raw_pool[:, ci] - 1.0                        # c in [0,1] -> [-1,1]

    np.savez_compressed(
        out_path,
        features=features.astype(np.float32),
        compliance=raw_pool[:, ci].astype(np.float32),
        price=pool_df["SalePrice"].to_numpy(dtype=np.float64),
        X=X, feature_names=np.array(prep.feature_names),
        split=np.array(split_labels), ames_row=np.array(rows),
        env_feature_names=np.array(ENV_FEATURES),
    )
    return features, raw_pool[:, ci], pool_df["SalePrice"].to_numpy(), np.array(split_labels), X


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/raw/AmesHousing.csv")
    ap.add_argument("--splits", default="data/splits.json")
    ap.add_argument("--out", default="data/property_pool.npz")
    a = ap.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    feats, comp, price, split, X = build(a.csv, a.splits, a.out)
    print(f"Wrote {a.out}: {len(price)} properties "
          f"(val={int((split=='val').sum())}, test={int((split=='test').sum())}), "
          f"env features {feats.shape}, processed X {X.shape}")
    print(f"compliant (c >= 0.7): {np.mean(comp >= 0.7):.0%} | "
          f"price median ${np.median(price):,.0f}, max ${price.max():,.0f}")