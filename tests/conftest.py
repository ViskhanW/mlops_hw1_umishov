
import pandas as pd
import pytest

from src.pipeline import REQUIRED_COLUMNS


@pytest.fixture
def raw_listings():
    rows = [
        ("1001", "51.50", "-0.12", "2", "1", "1", "1", "2",
         "2024-01-01", "Westminster", "Entire home", "Entire home/apt", "120"),
        ("1001", "51.50", "-0.12", "2", "1", "1", "1", "2",
         "2024-02-01", "Westminster", "Entire home", "Entire home/apt", "125"),
        ("1002", "51.51", "-0.13", "3", "1.5", "2", "2", "2",
         "2024-01-01", "Camden", "Apartment", "Entire home/apt", "150"),
        ("1003", "51.52", "-0.14", "1", "1", "1", "1", "1",
         "2024-01-01", "Hackney", "Private room", "Private room", "75"),
        ("1004", "51.53", "-0.15", "4", "2", "2", "3", "3",
         "2024-01-01", "Islington", "Apartment", "Entire home/apt", "200"),
        ("1005", "51.54", "-0.16", "2", "1", "1", "1", "2",
         "2024-01-01", "Lambeth", "Private room", "Private room", "90"),
    ]

    df = pd.DataFrame(rows, columns=REQUIRED_COLUMNS)

    return pd.concat([df, df.iloc[[0]]], ignore_index=True)
