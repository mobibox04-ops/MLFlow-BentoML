import os
import sys
import datetime as dt
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import mlflow
import bentoml
from pydantic import BaseModel, Field

from postprocess import night_clamp

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.abspath(os.path.join(THIS_DIR, ".."))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from weather_openmeteo import (
    OPEN_METEO_FEATURE_COLUMNS,
    fetch_open_meteo_for_timestamp,
    pick_weather_row_for_timestamp,
)


# ----------------------------
# Config
# ----------------------------
DEFAULT_MODEL_URIS = {
    "5m":  "models:/E3_GSY8B_e_kwh_5m_h005m_xgboost@prod",
    "10m": "models:/E3_GSY8B_e_kwh_5m_h010m_xgboost@prod",
    "60m": "models:/E3_GSY8B_e_kwh_5m_h060m_xgboost@staging",
}

DEFAULT_SRAD_THRESHOLD = float(os.getenv("DAYLIGHT_SRAD_THRESHOLD", "20.0"))
ADMIN_TOKEN = os.getenv("ADMIN_TOKEN", "")  # mete isto no env do bentoml
WEATHER_AUTO_FETCH = os.getenv("WEATHER_AUTO_FETCH", "false").lower() == "true"
WEATHER_REQUIRE_FOR_MODEL = os.getenv("WEATHER_REQUIRE_FOR_MODEL", "false").lower() == "true"
WEATHER_LAT = os.getenv("WEATHER_LAT")
WEATHER_LON = os.getenv("WEATHER_LON")
WEATHER_TIMEZONE = os.getenv("WEATHER_TIMEZONE", "UTC")
WEATHER_HOURLY_VARS = [
    x.strip()
    for x in os.getenv(
        "WEATHER_HOURLY_VARS",
        "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m",
    ).split(",")
    if x.strip()
]


def _load_model_uris_from_env() -> Dict[str, str]:
    """
    Supports single- or multi-horizon deployment:
      - BENTO_HORIZONS=5m,10m,60m
      - MODEL_URI_5M=...
      - MODEL_URI_10M=...
      - MODEL_URI_60M=...
    """
    horizons_raw = os.getenv("BENTO_HORIZONS", "")
    if not horizons_raw.strip():
        return dict(DEFAULT_MODEL_URIS)

    horizons = [h.strip().lower() for h in horizons_raw.split(",") if h.strip()]
    out: Dict[str, str] = {}
    for h in horizons:
        env_key = f"MODEL_URI_{h.upper()}"
        uri = os.getenv(env_key)
        if uri:
            out[h] = uri
        elif h in DEFAULT_MODEL_URIS:
            out[h] = DEFAULT_MODEL_URIS[h]
        else:
            raise RuntimeError(f"Missing {env_key} for horizon '{h}' and no default available.")

    if not out:
        raise RuntimeError("BENTO_HORIZONS is set but no model URIs resolved.")
    return out


MODEL_URIS = _load_model_uris_from_env()

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI")
if MLFLOW_TRACKING_URI:
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

_MODEL_CACHE: Dict[str, Any] = {}

def clear_model_cache():
    _MODEL_CACHE.clear()

def warmup_models(horizons: Optional[list[str]] = None):
    hs = horizons or list(MODEL_URIS.keys())
    loaded = []
    for h in hs:
        m = get_model(h)  # isto vai carregar e meter em cache
        loaded.append(MODEL_URIS[h])
    return loaded


def get_model(horizon: str):
    if horizon not in MODEL_URIS:
        raise ValueError(f"Unsupported horizon '{horizon}'. Supported: {list(MODEL_URIS.keys())}")

    uri = MODEL_URIS[horizon]
    if uri not in _MODEL_CACHE:
        _MODEL_CACHE[uri] = mlflow.pyfunc.load_model(uri)
    return _MODEL_CACHE[uri]

def get_expected_columns_from_sklearn_pipeline(pyfunc_model) -> list[str]:
    """
    Extract expected feature columns from the underlying sklearn Pipeline.
    Works when the MLflow pyfunc model wraps an sklearn pipeline with a ColumnTransformer.
    """
    # mlflow.pyfunc.PyFuncModel wraps underlying model in _model_impl.sklearn_model
    impl = getattr(pyfunc_model, "_model_impl", None)
    sk_model = getattr(impl, "sklearn_model", None) if impl is not None else None
    if sk_model is None:
        return []

    # Expect: Pipeline with named_steps["preprocess"] being ColumnTransformer
    preprocess = sk_model.named_steps.get("preprocess", None) if hasattr(sk_model, "named_steps") else None
    if preprocess is None:
        return []

    # During fit, ColumnTransformer defines transformers_
    # First transformer: ("num", <pipeline>, numeric_features)
    try:
        cols = preprocess.transformers_[0][2]
        return list(cols)
    except Exception:
        # Fallback: try transformers definition
        try:
            cols = preprocess.transformers[0][2]
            return list(cols)
        except Exception:
            return []


def align_features_to_expected(features: dict, expected_cols: list[str]) -> pd.DataFrame:
    """
    Builds a single-row DataFrame with exactly the expected columns.
    Missing -> NaN, extras ignored, order enforced.
    """
    row = {}
    for c in expected_cols:
        row[c] = features.get(c, np.nan)
    return pd.DataFrame([row], columns=expected_cols)


def expected_columns_from_mlflow(model) -> list[str]:
    """
    Try to get expected input columns from MLflow model signature.
    """
    sig = model.metadata.get_input_schema()
    # schema.inputs is a list of ColSpec; each has .name
    return [c.name for c in sig.inputs] if sig and sig.inputs else []


def align_features(X: pd.DataFrame, expected_cols: list[str]) -> pd.DataFrame:
    """
    - Add missing expected columns as NaN
    - Drop extra columns
    - Reorder columns to expected order
    """
    if not expected_cols:
        # If signature missing, do nothing (best effort)
        return X

    for c in expected_cols:
        if c not in X.columns:
            X[c] = np.nan

    # keep only expected cols and order them
    X = X[expected_cols]
    return X


def _fill_weather_features_if_needed(features: Dict[str, float], expected_cols: list[str], timestamp_iso: Optional[str]) -> tuple[Dict[str, float], list[str]]:
    out = dict(features)
    needed = [c for c in expected_cols if c in OPEN_METEO_FEATURE_COLUMNS and pd.isna(out.get(c, np.nan))]
    if not needed:
        return out, []
    if not WEATHER_AUTO_FETCH:
        return out, []
    if WEATHER_LAT is None or WEATHER_LON is None:
        return out, []

    try:
        ts = dt.datetime.fromisoformat(timestamp_iso) if timestamp_iso else dt.datetime.utcnow()
    except Exception:
        ts = dt.datetime.utcnow()

    wx = fetch_open_meteo_for_timestamp(
        latitude=float(WEATHER_LAT),
        longitude=float(WEATHER_LON),
        timestamp=ts,
        hourly_vars=WEATHER_HOURLY_VARS,
        timezone=WEATHER_TIMEZONE,
    )
    row = pick_weather_row_for_timestamp(wx, ts)

    filled = []
    for c in needed:
        if c in row and pd.notna(row[c]):
            out[c] = float(row[c])
            filled.append(c)
    return out, filled


# ----------------------------
# IO Schemas (new-style)
# ----------------------------
class PredictRequest(BaseModel):
    horizon: str = Field(..., description="Forecast horizon: 5m, 10m, 60m")
    features: Dict[str, float] = Field(..., description="Feature vector (same columns as training)")


class PredictResponse(BaseModel):
    horizon: str
    prediction_kwh: float
    model_uri: str
    srad_threshold: float
    weather_filled_features: list[str]


class HealthResponse(BaseModel):
    status: str
    supported_horizons: list[str]
    loaded_models: list[str]
    srad_threshold: float
    weather_auto_fetch: bool

class AdminRequest(BaseModel):
    token: str
    horizons: Optional[list[str]] = None  # ex: ["5m","10m"]

class ReloadResponse(BaseModel):
    status: str
    cleared: bool
    warmed_up: bool
    loaded_models: list[str]


# ----------------------------
# BentoML Service (new-style)
# ----------------------------
@bentoml.service(name="e3_energy_forecast_aiaas")
class EnergyForecastAIaaS:
    @bentoml.api
    def reload(self, token: str, horizons: Optional[list[str]] = None, warmup: bool = True) -> ReloadResponse:
        if ADMIN_TOKEN and token != ADMIN_TOKEN:
            # não revelar muito
            raise RuntimeError("Unauthorized")

        clear_model_cache()

        loaded = []
        if warmup:
            loaded = warmup_models(horizons=horizons)

        return ReloadResponse(
            status="ok",
            cleared=True,
            warmed_up=warmup,
            loaded_models=loaded,
        )

    @bentoml.api
    def health(self) -> HealthResponse:
        return HealthResponse(
            status="ok",
            supported_horizons=list(MODEL_URIS.keys()),
            loaded_models=list(_MODEL_CACHE.keys()),
            srad_threshold=DEFAULT_SRAD_THRESHOLD,
            weather_auto_fetch=WEATHER_AUTO_FETCH,
        )

    @bentoml.api
    def predict(self, horizon: str, features: Dict[str, float], timestamp_iso: Optional[str] = None) -> PredictResponse:
        model = get_model(horizon)

        expected_cols = get_expected_columns_from_sklearn_pipeline(model)
        if not expected_cols:
            raise RuntimeError(
                "Could not infer expected feature columns from the loaded model. "
                "This model was likely logged without a usable signature and without a sklearn pipeline structure."
            )

        prepared_features, weather_filled = _fill_weather_features_if_needed(
            features=features,
            expected_cols=expected_cols,
            timestamp_iso=timestamp_iso,
        )

        missing_weather = [c for c in expected_cols if c in OPEN_METEO_FEATURE_COLUMNS and pd.isna(prepared_features.get(c, np.nan))]
        if WEATHER_REQUIRE_FOR_MODEL and missing_weather:
            raise RuntimeError(
                f"Missing weather features required by model: {missing_weather}. "
                "Configure WEATHER_AUTO_FETCH/WEATHER_LAT/WEATHER_LON or provide them in request.features."
            )

        X = align_features_to_expected(prepared_features, expected_cols)

        try:
            y_pred = model.predict(X)
        except Exception as e:
            missing = [c for c in expected_cols if c not in prepared_features]
            raise RuntimeError(
                f"Model prediction failed. Missing_cols={missing[:30]} (showing up to 30). "
                f"Total_expected={len(expected_cols)}. Original_error={repr(e)}"
            )

        # night clamp (works even if srad missing -> becomes NaN, clamp won't apply)
        if "srad_w_m2" in X.columns and pd.notna(X.loc[0, "srad_w_m2"]):
            y_pred = night_clamp(y_pred, np.array([X.loc[0, "srad_w_m2"]]), threshold=DEFAULT_SRAD_THRESHOLD)

        pred = float(np.asarray(y_pred).ravel()[0])

        return PredictResponse(
            horizon=horizon,
            prediction_kwh=pred,
            model_uri=MODEL_URIS[horizon],
            srad_threshold=DEFAULT_SRAD_THRESHOLD,
            weather_filled_features=weather_filled,
        )
