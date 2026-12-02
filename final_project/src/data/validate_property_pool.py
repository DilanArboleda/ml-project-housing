
"""Validate property pool integrity and dataset partition consistency.

Usage:
    python -m src.data.validate_property_pool
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def require(condition: bool, message: str) -> None:
    """Raise an explicit error when an integrity check fails."""
    if not condition:
        raise ValueError(message)


def validate_pool(pool_path: str, splits_path: str) -> dict:
    """Validate property arrays, feature bounds and dataset splits."""

    with np.load(pool_path, allow_pickle=False) as data:
        pool = {key: data[key] for key in data.files}

    required_keys = {
        "features",
        "compliance",
        "price",
        "X",
        "feature_names",
        "split",
        "ames_row",
        "env_feature_names",
        "mlp_estimate",
        "latent",
    }

    missing = required_keys - set(pool)
    require(not missing, f"Missing arrays: {sorted(missing)}")

    n_rows = len(pool["price"])

    require(n_rows > 0, "The property pool is empty.")

    row_keys = [
        "features",
        "compliance",
        "price",
        "X",
        "split",
        "ames_row",
        "mlp_estimate",
        "latent",
    ]

    for key in row_keys:
        require(
            len(pool[key]) == n_rows,
            f"Inconsistent row count in '{key}'.",
        )

    require(
        pool["features"].shape == (n_rows, 8),
        "Expected eight environment features per property.",
    )

    require(
        pool["X"].ndim == 2,
        "The preprocessed feature matrix must be two-dimensional.",
    )

    require(
        pool["X"].shape[1] == len(pool["feature_names"]),
        "The input feature schema does not match X.",
    )

    require(
        pool["latent"].ndim == 2,
        "The latent representation must be two-dimensional.",
    )

    for key in ["price", "compliance", "mlp_estimate"]:
        require(
            pool[key].shape == (n_rows,),
            f"Expected a one-dimensional array for '{key}'.",
        )

    numeric_keys = [
        "features",
        "compliance",
        "price",
        "X",
        "mlp_estimate",
        "latent",
    ]

    for key in numeric_keys:
        require(
            bool(np.isfinite(pool[key]).all()),
            f"Non-finite values found in '{key}'.",
        )

    require(
        bool(
            (pool["features"] >= -1.0).all()
            and (pool["features"] <= 1.0).all()
        ),
        "Environment features exceed [-1, 1].",
    )

    require(
        bool(
            (pool["compliance"] >= 0.0).all()
            and (pool["compliance"] <= 1.0).all()
        ),
        "Compliance scores exceed [0, 1].",
    )

    require(
        bool(
            np.allclose(
                pool["compliance"],
                (pool["features"][:, 3] + 1.0) / 2.0,
            )
        ),
        "Compliance scores do not match environment features.",
    )

    require(
        bool((pool["price"] > 0).all()),
        "Non-positive reference prices found.",
    )

    require(
        bool((pool["mlp_estimate"] > 0).all()),
        "Non-positive MLP estimates found.",
    )

    with open(splits_path, encoding="utf-8") as file:
        original_splits = json.load(file)

    train_ids = set(original_splits["train"])
    val_ids = set(original_splits["val"])
    test_ids = set(original_splits["test"])

    for name in ("train", "val", "test"):
        require(
            len(original_splits[name])
            == len(set(original_splits[name])),
            f"Duplicate indices in the original {name} split.",
        )

    require(
        not (train_ids & val_ids),
        "Original train and validation splits overlap.",
    )

    require(
        not (train_ids & test_ids),
        "Original train and test splits overlap.",
    )

    require(
        not (val_ids & test_ids),
        "Original validation and test splits overlap.",
    )

    labels = set(pool["split"].tolist())

    require(
        labels <= {"val", "test", "synth"},
        f"Unexpected split labels: {labels}",
    )

    pool_val = pool["ames_row"][pool["split"] == "val"]
    pool_test = pool["ames_row"][pool["split"] == "test"]
    pool_synth = pool["ames_row"][pool["split"] == "synth"]

    require(
        len(pool_val) == len(val_ids)
        and set(pool_val.tolist()) == val_ids,
        "Pool validation rows do not match the original split.",
    )

    require(
        len(pool_test) == len(test_ids)
        and set(pool_test.tolist()) == test_ids,
        "Pool test rows do not match the original split.",
    )

    require(
        bool((pool_synth == -1).all()),
        "Synthetic rows must use Ames row identifier -1.",
    )

    report = {
        "status": "passed",
        "total_properties": n_rows,
        "validation_properties": len(pool_val),
        "test_properties": len(pool_test),
        "synthetic_properties": len(pool_synth),
        "environment_feature_dim": int(pool["features"].shape[1]),
        "preprocessed_feature_dim": int(pool["X"].shape[1]),
        "latent_dim": int(pool["latent"].shape[1]),
        "latent_min": float(pool["latent"].min()),
        "latent_max": float(pool["latent"].max()),
        "compliance_consistent": True,
        "finite_arrays": True,
        "positive_prices": True,
        "positive_mlp_estimates": True,
        "dataset_splits_disjoint": True,
    }

    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate the enriched property pool."
    )

    parser.add_argument(
        "--pool",
        default="data/property_pool.npz",
    )

    parser.add_argument(
        "--splits",
        default="data/splits.json",
    )

    parser.add_argument(
        "--out",
        default="results/property_pool_validation.json",
    )

    args = parser.parse_args()

    report = validate_pool(args.pool, args.splits)

    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)

    print("=== Property pool validation ===")
    print(json.dumps(report, indent=2))
    print(f"\nValidation report saved to {output_path}")


if __name__ == "__main__":
    main()
