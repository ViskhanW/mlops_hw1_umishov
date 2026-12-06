"""FastAPI service for London listing price predictions."""

from __future__ import annotations

import os
import pickle
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from src.pipeline import FEATURES

MODEL_PATH = Path(os.getenv("MODEL_PATH", "/app/artifacts/model.pkl"))


class PredictionRequest(BaseModel):
    """Raw listing features; the saved sklearn Pipeline performs preprocessing."""
    model_config = ConfigDict(extra="forbid")

    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    accommodates: int = Field(ge=1, le=100)
    bathrooms: float | None = Field(default=None, ge=0, le=100)
    bedrooms: float | None = Field(default=None, ge=0, le=100)
    beds: float | None = Field(default=None, ge=0, le=200)
    minimum_nights: float | None = Field(default=None, ge=1, le=3650)
    snapshot_date: date
    neighbourhood_cleansed: str = Field(min_length=1, max_length=100)
    property_type: str = Field(min_length=1, max_length=150)
    room_type: str = Field(min_length=1, max_length=100)


class PredictionResponse(BaseModel):
    predicted_price: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.is_file():
        raise RuntimeError(
            f"Model artifact not found at {MODEL_PATH}. Run the train service successfully first."
        )
    with MODEL_PATH.open("rb") as file:
        model = pickle.load(file)
    if not callable(getattr(model, "predict", None)):
        raise RuntimeError("Loaded artifact does not implement predict().")
    app.state.model = model
    yield
    app.state.model = None


app = FastAPI(
    title="London Listings Price Prediction API",
    description="Predict listing prices using a saved scikit-learn Pipeline.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health(request: Request) -> dict[str, str | bool]:
    return {
        "status": "ok",
        "model_loaded": getattr(request.app.state, "model", None) is not None,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest, request: Request) -> PredictionResponse:
    model = getattr(request.app.state, "model", None)
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")

    values = payload.model_dump()
    values["snapshot_date"] = values["snapshot_date"].isoformat()
    features = pd.DataFrame([values], columns=FEATURES)
    prediction = float(model.predict(features)[0])
    if not np.isfinite(prediction):
        raise HTTPException(status_code=500, detail="Model returned a non-finite prediction")
    return PredictionResponse(predicted_price=prediction)
