"""S3 data access and validation for the listings dataset."""

from __future__ import annotations

import os
from urllib.parse import urlparse

import boto3
import pandas as pd

from src.pipeline import GROUP_COLUMN, NUMERIC_FEATURES, CATEGORICAL_FEATURES, TARGET, REQUIRED_COLUMNS


def parse_s3_uri(s3_uri: str) -> tuple[str, str]:
    parsed = urlparse(s3_uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.lstrip("/"):
        raise ValueError("S3_URI must have the form s3://bucket/path/to/listings.csv")
    return parsed.netloc, parsed.path.lstrip("/")


def create_s3_client():
    """Create an S3 client using boto3's environment credential chain."""
    kwargs = {}
    endpoint_url = os.getenv("S3_ENDPOINT_URL")
    region = os.getenv("AWS_DEFAULT_REGION") or os.getenv("AWS_REGION")
    if endpoint_url:
        kwargs["endpoint_url"] = endpoint_url
    if region:
        kwargs["region_name"] = region
    return boto3.client("s3", **kwargs)


def load_csv_from_s3(s3_uri: str) -> pd.DataFrame:
    bucket, key = parse_s3_uri(s3_uri)
    response = create_s3_client().get_object(Bucket=bucket, Key=key)
    try:
        return pd.read_csv(response["Body"])
    finally:
        response["Body"].close()


def validate_training_data(df: pd.DataFrame) -> pd.DataFrame:
    """Validate required fields, remove exact duplicate rows, and normalize dtypes."""
    missing = sorted(set(REQUIRED_COLUMNS) - set(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    clean = df[REQUIRED_COLUMNS].drop_duplicates().copy()
    clean[GROUP_COLUMN] = pd.to_numeric(clean[GROUP_COLUMN], errors="raise")
    for column in NUMERIC_FEATURES + [TARGET]:
        clean[column] = pd.to_numeric(clean[column], errors="raise")

    clean["snapshot_date"] = pd.to_datetime(
        clean["snapshot_date"], errors="raise"
    ).dt.strftime("%Y-%m-%d")

    if clean[GROUP_COLUMN].isna().any():
        raise ValueError(f"{GROUP_COLUMN} contains missing values")
    if clean[TARGET].isna().any():
        raise ValueError(f"Target {TARGET!r} contains missing values")
    if (clean[TARGET] <= 0).any():
        raise ValueError("All target prices must be strictly positive for log1p transform")
    if clean[GROUP_COLUMN].nunique() < 2:
        raise ValueError("At least two unique listing_id groups are required")
    if len(clean) < 5:
        raise ValueError("At least 5 rows are required for training")

    return clean
