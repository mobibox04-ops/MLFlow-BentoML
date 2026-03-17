import argparse
import json
import os
import sys
from typing import Dict, Any, Optional

import numpy as np
import pandas as pd
import requests
import mlflow

# Ensure we can import from src/
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.abspath(os.path.join(THIS_DIR, ".."))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)
DEFAULT_SITE_METADATA = os.path.abspath(
    os.path.join(THIS_DIR, "..", "..", "..", "data", "raw", "1YearHistoricalData", "solar_park_metadata.json")
)

# Import your training feature builder (single source of truth)
from train import load_dataset, build_supervised  # type: ignore

# Import same postprocess used by the service
from postprocess import night_clamp  # type: ignore
from weather_openmeteo import (  # type: ignore
    OPEN_METEO_FEATURE_COLUMNS,
    fetch_open_meteo_for_timestamp,
    pick_weather_row_for_timestamp,
)


DEFAULT_MODEL_URIS = {
    "5m":  "models:/E3_GSY8B_e_kwh_5m_h005m_winner@prod",
    "10m": "models:/E3_GSY8B_e_kwh_5m_h010m_winner@prod",
    "60m": "models:/E3_GSY8B_e_kwh_5m_h060m_winner@staging",
}

def horizon_to_steps(horizon: str) -> int:
    horizon = horizon.strip().lower()
    if not horizon.endswith("m"):
        raise ValueError("Horizon must be like 5m, 10m, 60m, 300m")
    minutes = int(horizon[:-1])
    if minutes % 5 != 0:
        raise ValueError("This pipeline assumes 5-minute base steps (minutes must be multiple of 5).")
    return minutes // 5

def build_feature_row(
    df_raw: pd.DataFrame,
    horizon: str,
    srad_threshold: float = 20.0,
    min_target: float = 0.05,
) -> Dict[str, float]:

    h_steps = horizon_to_steps(horizon)
    sup = build_supervised(df_raw, horizon_steps=h_steps)

    feature_cols = [c for c in sup.columns if c not in ["timestamp", "system_key", "y"]]
    feature_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(sup[c])]

    # --- daylight filter ---
    daylight = sup[
        (sup["srad_w_m2"] > srad_threshold) &
        (sup["y"] > min_target)
    ]

    if daylight.empty:
        raise RuntimeError("No daylight samples found. Check threshold or dataset.")

    # Pick a representative daylight row (middle of the day set)
    row = daylight.iloc[len(daylight) // 2]

    features = {c: float(row[c]) for c in feature_cols}
    return features, float(row["y"]), pd.to_datetime(row["timestamp"]).to_pydatetime()


def load_geo_from_metadata(path: Optional[str]) -> tuple[Optional[float], Optional[float], Optional[str]]:
    if not path:
        return None, None, None
    p = os.path.expanduser(path)
    if not os.path.exists(p):
        return None, None, None
    try:
        with open(p, "r", encoding="utf-8") as f:
            obj = json.load(f)
        loc = obj.get("solar_park", {}).get("location", {})
        lat = loc.get("latitude")
        lon = loc.get("longitude")
        tz = loc.get("timezone")
        return (float(lat) if lat is not None else None,
                float(lon) if lon is not None else None,
                str(tz) if tz else None)
    except Exception:
        return None, None, None


def expected_columns_from_model(model) -> list[str]:
    # 1) Best effort from signature
    schema = model.metadata.get_input_schema()
    if schema and schema.inputs:
        cols = [c.name for c in schema.inputs if c.name]
        if cols:
            return cols

    # 2) Fallback: inspect underlying sklearn pipeline like service.py does
    impl = getattr(model, "_model_impl", None)
    sk_model = getattr(impl, "sklearn_model", None) if impl is not None else None
    if sk_model is not None and hasattr(sk_model, "named_steps"):
        preprocess = sk_model.named_steps.get("preprocess")
        if preprocess is not None:
            try:
                return list(preprocess.transformers_[0][2])
            except Exception:
                try:
                    return list(preprocess.transformers[0][2])
                except Exception:
                    pass
    return []


def fill_weather_if_needed(
    features: Dict[str, float],
    expected_cols: list[str],
    timestamp,
    latitude: Optional[float],
    longitude: Optional[float],
    timezone: str,
    hourly_vars: list[str],
) -> tuple[Dict[str, float], list[str]]:
    out = dict(features)
    needed = [c for c in expected_cols if c in OPEN_METEO_FEATURE_COLUMNS and c not in out]
    if not needed:
        return out, []
    if latitude is None or longitude is None:
        return out, []

    wx = fetch_open_meteo_for_timestamp(
        latitude=float(latitude),
        longitude=float(longitude),
        timestamp=timestamp,
        hourly_vars=hourly_vars,
        timezone=timezone,
    )
    row = pick_weather_row_for_timestamp(wx, timestamp)
    filled = []
    for c in needed:
        if c in row and pd.notna(row[c]):
            out[c] = float(row[c])
            filled.append(c)
    return out, filled


def predict_local(
    model_uri: str,
    features: Dict[str, float],
    timestamp,
    srad_threshold: float,
    weather_fetch_if_needed: bool,
    weather_lat: Optional[float],
    weather_lon: Optional[float],
    weather_timezone: str,
    weather_hourly_vars: list[str],
):
    model = mlflow.pyfunc.load_model(model_uri)
    expected_cols = expected_columns_from_model(model)

    features_used = dict(features)
    filled_weather = []
    if weather_fetch_if_needed:
        features_used, filled_weather = fill_weather_if_needed(
            features=features_used,
            expected_cols=expected_cols,
            timestamp=timestamp,
            latitude=weather_lat,
            longitude=weather_lon,
            timezone=weather_timezone,
            hourly_vars=weather_hourly_vars,
        )

    if expected_cols:
        row = {c: features_used.get(c, np.nan) for c in expected_cols}
        X = pd.DataFrame([row], columns=expected_cols)
    else:
        X = pd.DataFrame([features_used])
    y_pred = model.predict(X)
    y_pred = np.asarray(y_pred).ravel()

    # Apply same postprocess as the service
    if "srad_w_m2" in X.columns:
        y_pred = night_clamp(y_pred, X["srad_w_m2"].values, threshold=srad_threshold)

    return float(y_pred[0]), features_used, filled_weather, expected_cols

def predict_api(api_url: str, horizon: str, features: Dict[str, float], timestamp_iso: str) -> Dict[str, Any]:
    url = api_url.rstrip("/") + "/predict"
    payload = {"horizon": horizon, "features": features, "timestamp_iso": timestamp_iso}
    r = requests.post(url, json=payload, timeout=30)
    try:
        body = r.json()
    except Exception:
        body = {"raw": r.text}

    if r.status_code != 200:
        raise RuntimeError(f"API error {r.status_code}: {body}")

    return body

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Path to raw CSV")
    ap.add_argument("--tracking-uri", default="http://127.0.0.1:5000", help="MLflow tracking URI")
    ap.add_argument("--api-url", default="http://127.0.0.1:3000", help="BentoML service base URL")
    ap.add_argument("--horizon", default="5m", choices=["5m", "10m", "60m"], help="Horizon to test")
    ap.add_argument("--model-uri", default=None, help="Override model URI; else uses default mapping")
    ap.add_argument("--srad-threshold", type=float, default=20.0, help="Night clamp irradiance threshold")
    ap.add_argument("--atol", type=float, default=1e-6, help="Absolute tolerance for equality check")
    ap.add_argument("--print-payload", action="store_true", help="Print payload sent to API")
    ap.add_argument("--weather-fetch-if-needed", action="store_true", help="Fetch meteo features if required by model")
    ap.add_argument("--site-metadata", default=DEFAULT_SITE_METADATA)
    ap.add_argument("--weather-lat", type=float, default=None)
    ap.add_argument("--weather-lon", type=float, default=None)
    ap.add_argument("--weather-timezone", default="UTC")
    ap.add_argument("--weather-hourly-vars", default="temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m")
    ap.add_argument(
        "--api-weather-source",
        choices=["local", "service"],
        default="local",
        help="local: send features already weather-filled by client; service: send raw features and let Bento fill weather",
    )
    args = ap.parse_args()

    mlflow.set_tracking_uri(args.tracking_uri)

    model_uri = args.model_uri or DEFAULT_MODEL_URIS[args.horizon]

    # Load raw
    df_raw = load_dataset(args.data)

    # Build one full feature row (same as training)
    features, y_true, ts_ref = build_feature_row(df_raw, args.horizon)
    ts_iso = ts_ref.isoformat()

    lat, lon, tz_meta = load_geo_from_metadata(args.site_metadata)
    weather_lat = args.weather_lat if args.weather_lat is not None else lat
    weather_lon = args.weather_lon if args.weather_lon is not None else lon
    weather_tz = args.weather_timezone
    if weather_tz == "UTC" and tz_meta:
        weather_tz = tz_meta
    hourly_vars = [x.strip() for x in args.weather_hourly_vars.split(",") if x.strip()]
    

    if args.print_payload:
        print("=== Payload ===")
        print(json.dumps({"horizon": args.horizon, "features": features}, indent=2)[:4000])

    # Local predict (MLflow)
    y_local, features_used, local_filled, expected_cols = predict_local(
        model_uri=model_uri,
        features=features,
        timestamp=ts_ref,
        srad_threshold=args.srad_threshold,
        weather_fetch_if_needed=args.weather_fetch_if_needed,
        weather_lat=weather_lat,
        weather_lon=weather_lon,
        weather_timezone=weather_tz,
        weather_hourly_vars=hourly_vars,
    )

    # API predict (BentoML)
    api_features = features_used if args.api_weather_source == "local" else features
    resp = predict_api(args.api_url, args.horizon, api_features, ts_iso)
    y_api = float(resp["prediction_kwh"])

    # Compare
    diff = abs(y_api - y_local)
    ok = diff <= args.atol

    abs_error = abs(y_api - y_true)
    rel_error = abs_error / max(abs(y_true), 1e-9) * 100.0
    print("\n=== Inference Consistency Test ===")
    print(f"Horizon:        {args.horizon}")
    print(f"Model URI:      {model_uri}")
    print(f"Local (MLflow): {y_local:.10f}")
    print(f"API (BentoML):  {y_api:.10f}")
    print(f"Abs diff:       {diff:.10f}")
    print(f"Tolerance:      {args.atol}")
    print(f"Result:         {'PASS ✅' if ok else 'FAIL ❌'}")
    print(f"Ground truth (dataset y): {y_true:.10f}")
    print(f"Prediction (API):         {y_api:.10f}")
    print(f"Abs error:                {abs_error:.10f}")
    print(f"Rel error (%):            {rel_error:.4f}")
    print(f"Timestamp ref:            {ts_iso}")
    print(f"Input features expected:  {len(expected_cols)}")
    weather_expected = [c for c in expected_cols if c in OPEN_METEO_FEATURE_COLUMNS]
    print(f"Weather expected cols:    {weather_expected}")
    if args.weather_fetch_if_needed:
        print(f"Weather filled (local):   {local_filled}")
    print(f"Weather filled (service): {resp.get('weather_filled_features', [])}")

    # Helpful sanity: show srad and clamp expectation
    if "srad_w_m2" in features_used:
        print(f"srad_w_m2:      {features_used['srad_w_m2']:.3f} (threshold={args.srad_threshold})")

    if not ok:
        raise SystemExit(2)

if __name__ == "__main__":
    main()
