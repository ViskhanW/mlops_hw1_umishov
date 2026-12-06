"""Train the listings price Pipeline from S3 and save model.pkl."""

from __future__ import annotations

import argparse
import os
import pickle
from pathlib import Path

from sklearn.model_selection import GroupShuffleSplit

from src.data import load_csv_from_s3, validate_training_data
from src.pipeline import FEATURES, GROUP_COLUMN, RANDOM_STATE, TARGET, build_pipeline, calculate_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a London listings price model from S3.")
    parser.add_argument("--s3-uri", default=os.getenv("S3_URI"))
    parser.add_argument("--model-path", default=os.getenv("MODEL_PATH", "artifacts/model.pkl"))
    parser.add_argument("--test-size", type=float, default=float(os.getenv("TEST_SIZE", "0.2")))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.s3_uri:
        raise ValueError("Set S3_URI or pass --s3-uri, e.g. s3://bucket/prepared/listings.csv")
    if not 0.0 < args.test_size < 1.0:
        raise ValueError("TEST_SIZE must be between 0 and 1")

    print(f"Loading dataset from {args.s3_uri}")
    raw_df = load_csv_from_s3(args.s3_uri)
    raw_rows = len(raw_df)
    df = validate_training_data(raw_df)
    print(f"Rows loaded: {raw_rows:,}; after exact duplicate removal: {len(df):,}")
    print(f"Unique listing_id groups: {df[GROUP_COLUMN].nunique():,}")

    X = df[FEATURES].copy()
    y = df[TARGET].copy()
    groups = df[GROUP_COLUMN]
    splitter = GroupShuffleSplit(n_splits=1, test_size=args.test_size, random_state=RANDOM_STATE)
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    train_groups = set(groups.iloc[train_idx])
    test_groups = set(groups.iloc[test_idx])
    overlap = train_groups.intersection(test_groups)
    if overlap:
        raise RuntimeError(f"Group leakage detected: {len(overlap)} listing_id values overlap")

    print(f"Train rows: {len(X_train):,}; test rows: {len(X_test):,}")
    print(f"Train groups: {len(train_groups):,}; test groups: {len(test_groups):,}; overlap: {len(overlap)}")

    model = build_pipeline()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = calculate_metrics(y_test, predictions)

    print("Test metrics (price units):")
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}")

    model_path = Path(args.model_path).expanduser()
    if not model_path.is_absolute():
        model_path = Path.cwd() / model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = model_path.with_name(model_path.name + ".tmp")
    try:
        with temporary_path.open("wb") as file:
            pickle.dump(model, file, protocol=pickle.HIGHEST_PROTOCOL)
        temporary_path.replace(model_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()

    print(f"Saved model to: {model_path}")
    print(f"Artifact size: {model_path.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
