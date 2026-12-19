
import pickle

import numpy as np
from fastapi.testclient import TestClient

import api.app as api_app

from src.pipeline import FEATURES


class FakeModel:
    def predict(self, X):
        assert len(X) == 1
        assert list(X.columns) == FEATURES
        return np.array([123.45])


def test_predict_endpoint(monkeypatch, tmp_path):
    model_path = tmp_path / "model.pkl"

    with model_path.open("wb") as file:
        pickle.dump(FakeModel(), file)

    monkeypatch.setattr(api_app, "MODEL_PATH", model_path)

    with TestClient(api_app.app) as client:
        response = client.post(
            "/predict",
            json={
                "latitude": 51.5,
                "longitude": -0.12,
                "accommodates": 2,
                "bathrooms": 1,
                "bedrooms": 1,
                "beds": 1,
                "minimum_nights": 2,
                "snapshot_date": "2024-01-01",
                "neighbourhood_cleansed": "Westminster",
                "property_type": "Entire home",
                "room_type": "Entire home/apt",
            },
        )

    assert response.status_code == 200
    assert response.json() == {"predicted_price": 123.45}


def test_predict_invalid_request(monkeypatch, tmp_path):
    model_path = tmp_path / "model.pkl"

    with model_path.open("wb") as file:
        pickle.dump(FakeModel(), file)

    monkeypatch.setattr(api_app, "MODEL_PATH", model_path)

    with TestClient(api_app.app) as client:
        response = client.post(
            "/predict",
            json={
                "latitude": 150,
                "longitude": -0.12,
                "accommodates": 2,
                "snapshot_date": "2024-01-01",
                "neighbourhood_cleansed": "Westminster",
                "property_type": "Entire home",
                "room_type": "Entire home/apt",
            },
        )

    assert response.status_code == 422
