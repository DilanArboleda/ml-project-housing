"""Shared helpers: W1 preprocessing of the train/val rows (same pipeline that builds the pool)."""
from __future__ import annotations
import json
import numpy as np
import pandas as pd

from src.data.ames_preprocessing import AmesPreprocessor


def load_partitions(csv, splits_path):
    """Returns prep (fitted on train), train_df, and (X, y_log, y_raw) for train and val."""
    df = pd.read_csv(csv)
    sp = json.load(open(splits_path))
    train_df = df.iloc[sp["train"]].reset_index(drop=True)
    val_df = df.iloc[sp["val"]].reset_index(drop=True)
    prep = AmesPreprocessor().fit(train_df)
    Xtr, ytr_log, ytr_raw = prep.transform(train_df, is_train=True)
    Xva, yva_log, yva_raw = prep.transform(val_df, is_train=False)
    return prep, train_df, (Xtr.astype(np.float32), ytr_log, ytr_raw), (Xva.astype(np.float32), yva_log, yva_raw)


def standardizer(X):
    mean = X.mean(0).astype(np.float32)
    scale = np.where(X.std(0) < 1e-8, 1.0, X.std(0)).astype(np.float32)
    return mean, scale