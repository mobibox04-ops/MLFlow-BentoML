import os
from typing import Any, Dict

import bentoml
import mlflow
import numpy as np
import pandas as pd
from pydantic import BaseModel


PROBLEM_TYPE = "normal_vs_active"
WINDOW = "60s"
DEFAULT_MODEL_URI = ""
ADMIN_TOKEN = os.getenv("ADMIN_TOKEN", "")
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI")
MODEL_URI = os.getenv("MODEL_URI") or os.getenv("MODEL_URI__normal_vs_active__60s") or DEFAULT_MODEL_URI

if MLFLOW_TRACKING_URI:
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

_MODEL_CACHE: Dict[str, Any] = {}


def clear_model_cache():
    _MODEL_CACHE.clear()


def supported_pairs() -> list[str]:
    return [f"{PROBLEM_TYPE}:{WINDOW}"]


def warmup_model() -> list[str]:
    if not MODEL_URI:
        return []
    get_model()
    return supported_pairs()


def get_model():
    if not MODEL_URI:
        raise RuntimeError("MODEL_URI is not configured. Train and promote a model first.")
    if MODEL_URI not in _MODEL_CACHE:
        _MODEL_CACHE[MODEL_URI] = mlflow.pyfunc.load_model(MODEL_URI)
    return _MODEL_CACHE[MODEL_URI]


def get_expected_columns_from_model(pyfunc_model) -> list[str]:
    schema = pyfunc_model.metadata.get_input_schema()
    if schema and schema.inputs:
        cols = [column.name for column in schema.inputs if column.name]
        if cols:
            return cols

    impl = getattr(pyfunc_model, "_model_impl", None)
    sk_model = getattr(impl, "sklearn_model", None) if impl is not None else None
    if sk_model is None:
        return []

    cols = getattr(sk_model, "feature_names_in_", None)
    if cols is not None and len(cols):
        return [str(col) for col in cols]

    preprocess = sk_model.named_steps.get("preprocess", None) if hasattr(sk_model, "named_steps") else None
    if preprocess is not None:
        try:
            return list(preprocess.transformers_[0][2])
        except Exception:
            try:
                return list(preprocess.transformers[0][2])
            except Exception:
                pass

    return []


def align_features_to_expected(features: dict, expected_cols: list[str]) -> pd.DataFrame:
    row = {column: features.get(column, np.nan) for column in expected_cols}
    return pd.DataFrame([row], columns=expected_cols)


class PredictResponse(BaseModel):
    problem_type: str
    window: str
    prediction_label: str
    model_uri: str


class HealthResponse(BaseModel):
    status: str
    supported_pairs: list[str]
    loaded_models: list[str]


class ReloadResponse(BaseModel):
    status: str
    cleared: bool
    warmed_up: bool
    loaded_pairs: list[str]


@bentoml.service(name="e1_cpe_profile_aiaas")
class E1CPEProfileAIaaS:
    @bentoml.api
    def reload(self, token: str, warmup: bool = True) -> ReloadResponse:
        if ADMIN_TOKEN and token != ADMIN_TOKEN:
            raise RuntimeError("Unauthorized")

        clear_model_cache()
        loaded = warmup_model() if warmup else []
        return ReloadResponse(status="ok", cleared=True, warmed_up=warmup, loaded_pairs=loaded)

    @bentoml.api
    def health(self) -> HealthResponse:
        return HealthResponse(status="ok", supported_pairs=supported_pairs(), loaded_models=list(_MODEL_CACHE.keys()))

    @bentoml.api
    def predict(self, features: Dict[str, float]) -> PredictResponse:
        model = get_model()
        expected_cols = get_expected_columns_from_model(model)
        if not expected_cols:
            raise RuntimeError("Could not infer expected feature columns from the loaded model.")

        X = align_features_to_expected(features, expected_cols)
        try:
            y_pred = model.predict(X)
        except Exception as exc:
            missing = [column for column in expected_cols if column not in features]
            raise RuntimeError(
                f"Model prediction failed. Missing_cols={missing[:30]} (up to 30). "
                f"Total_expected={len(expected_cols)}. Original_error={repr(exc)}"
            )

        pred_label = str(np.asarray(y_pred).ravel()[0])
        return PredictResponse(
            problem_type=PROBLEM_TYPE,
            window=WINDOW,
            prediction_label=pred_label,
            model_uri=MODEL_URI,
        )
