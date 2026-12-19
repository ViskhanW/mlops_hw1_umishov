
import io

import pandas as pd
import pytest

from src import data


def test_parse_s3_uri():
    assert data.parse_s3_uri(
        "s3://test-bucket/listings/data.csv"
    ) == ("test-bucket", "listings/data.csv")


def test_parse_invalid_s3_uri():
    with pytest.raises(ValueError):
        data.parse_s3_uri("https://example.com/data.csv")


def test_load_csv_from_s3(monkeypatch, raw_listings):
    body = io.BytesIO(raw_listings.to_csv(index=False).encode())

    class FakeS3Client:
        def get_object(self, Bucket, Key):
            assert Bucket == "test-bucket"
            assert Key == "listings.csv"
            return {"Body": body}

    monkeypatch.setattr(
        data,
        "create_s3_client",
        lambda: FakeS3Client()
    )

    result = data.load_csv_from_s3("s3://test-bucket/listings.csv")

    assert result.shape == raw_listings.shape
    assert body.closed


def test_validate_training_data(raw_listings):
    clean = data.validate_training_data(raw_listings)

    assert len(clean) == 6
    assert not clean.duplicated().any()

    assert pd.api.types.is_numeric_dtype(clean["listing_id"])
    assert pd.api.types.is_numeric_dtype(clean["price"])

    assert clean["snapshot_date"].str.match(
        r"\d{4}-\d{2}-\d{2}"
    ).all()


def test_validate_training_data_missing_column(raw_listings):
    df = raw_listings.drop(columns=["room_type"])

    with pytest.raises(ValueError, match="missing required columns"):
        data.validate_training_data(df)


def test_validate_training_data_invalid_price(raw_listings):
    df = raw_listings.copy()
    df.loc[0, "price"] = "0"

    with pytest.raises(ValueError, match="strictly positive"):
        data.validate_training_data(df)
