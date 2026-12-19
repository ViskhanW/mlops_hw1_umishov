
import pickle

import numpy as np

from src.data import validate_training_data
from src.pipeline import FEATURES, TARGET, build_pipeline


def fit_test_pipeline(raw_listings):
    clean = validate_training_data(raw_listings)

    X = clean[FEATURES]
    y = clean[TARGET]

    model = build_pipeline()
    model.set_params(regressor__model__n_estimators=5)
    model.fit(X, y)

    return model, X


def test_pipeline_transform_and_predict(raw_listings):
    model, X = fit_test_pipeline(raw_listings)

    X_test = X.iloc[:2].copy()
    X_test.loc[X_test.index[0], "room_type"] = "New room type"

    preprocessor = model.regressor_.named_steps["preprocessor"]
    transformed = preprocessor.transform(X_test)

    predictions = model.predict(X_test)

    assert transformed.shape[0] == 2
    assert np.isfinite(transformed).all()
    assert len(predictions) == 2
    assert np.isfinite(predictions).all()


def test_pipeline_save_load(tmp_path, raw_listings):
    model, X = fit_test_pipeline(raw_listings)

    X_test = X.iloc[:2]
    original_predictions = model.predict(X_test)

    model_path = tmp_path / "model.pkl"

    with model_path.open("wb") as file:
        pickle.dump(model, file)

    with model_path.open("rb") as file:
        loaded_model = pickle.load(file)

    loaded_predictions = loaded_model.predict(X_test)

    np.testing.assert_allclose(
        original_predictions,
        loaded_predictions
    )
