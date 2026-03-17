import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import mlflow
import numpy as np
import pandas as pd
import requests

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.abspath(os.path.join(THIS_DIR, ".."))
ROOT_DIR = os.path.abspath(os.path.join(THIS_DIR, "..", "..", ".."))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from train_cpe_profile import build_windows_for_file, transform_labels  # type: ignore


DEFAULT_ENV_PATH = os.path.join(ROOT_DIR, "deploy", "env", "bentoml.env")


def infer_expected_label_from_filename(filename: str) -> Optional[str]:
    name = Path(filename).name
    if name == "CPE_normal.csv":
        raw = "normal"
    elif name == "CPE_medium.csv":
        raw = "medium"
    elif name == "CPE_high.csv":
        raw = "high"
    else:
        return None
    return str(transform_labels(pd.Series([raw])).iloc[0])


def read_model_uri_from_env(env_path: str) -> str:
    with open(env_path, "r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if not line.startswith("MODEL_URI="):
                continue
            return line.split("=", 1)[1].strip().strip('"')
    raise RuntimeError(f"MODEL_URI not found in {env_path}")


def build_feature_row(data_path: str, window_seconds: int, min_points: int):
    windows = build_windows_for_file(
        path=Path(data_path),
        label=None,
        window_seconds=window_seconds,
        stride_seconds=window_seconds,
        min_points=min_points,
    )
    row = windows.iloc[len(windows) // 2]
    feature_cols = [col for col in windows.columns if col not in {"window_start", "window_end", "session_file", "session_id", "label"}]
    features = {col: float(row[col]) for col in feature_cols}
    expected_label = infer_expected_label_from_filename(data_path)
    return features, expected_label, pd.to_datetime(row["window_start"]).to_pydatetime()


def expected_columns_from_model(model) -> list[str]:
    schema = model.metadata.get_input_schema()
    if schema and schema.inputs:
        cols = [column.name for column in schema.inputs if column.name]
        if cols:
            return cols

    impl = getattr(model, "_model_impl", None)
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


def predict_local(model_uri: str, features: Dict[str, float]):
    model = mlflow.pyfunc.load_model(model_uri)
    expected_cols = expected_columns_from_model(model)
    if expected_cols:
        row = {column: features.get(column, np.nan) for column in expected_cols}
        X = pd.DataFrame([row], columns=expected_cols)
    else:
        X = pd.DataFrame([features])
    y_pred = model.predict(X)
    return str(np.asarray(y_pred).ravel()[0]), expected_cols


def predict_api(api_url: str, features: Dict[str, float]) -> Dict[str, Any]:
    url = api_url.rstrip("/") + "/predict"
    response = requests.post(url, json={"features": features}, timeout=30)
    try:
        body = response.json()
    except Exception:
        body = {"raw": response.text}

    if response.status_code != 200:
        raise RuntimeError(f"API error {response.status_code}: {body}")
    return body


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to one CPE_*.csv file")
    parser.add_argument("--tracking-uri", default="http://127.0.0.1:5000")
    parser.add_argument("--api-url", default="http://127.0.0.1:3015")
    parser.add_argument("--window-seconds", type=int, default=60)
    parser.add_argument("--model-uri", default=None)
    parser.add_argument("--env-path", default=DEFAULT_ENV_PATH)
    parser.add_argument("--min-points", type=int, default=4)
    parser.add_argument("--print-payload", action="store_true", help="Print JSON payload for manual curl testing")
    args = parser.parse_args()

    mlflow.set_tracking_uri(args.tracking_uri)
    features, expected_label, ts_ref = build_feature_row(
        data_path=args.data,
        window_seconds=args.window_seconds,
        min_points=args.min_points,
    )

    model_uri = args.model_uri or read_model_uri_from_env(args.env_path)
    pred_local, expected_cols = predict_local(model_uri=model_uri, features=features)

    if args.print_payload:
        import json

        payload = {"features": features}
        print("=== Payload ===")
        print(json.dumps(payload, indent=2)[:12000])

    response = predict_api(args.api_url, features=features)
    pred_api = str(response["prediction_label"])

    print("\n=== CPE Inference Consistency Test ===")
    print(f"Data file:               {args.data}")
    print(f"Window:                  {args.window_seconds}s")
    print(f"Model URI:               {model_uri}")
    print(f"Local (MLflow):          {pred_local}")
    print(f"API (BentoML):           {pred_api}")
    print(f"Result:                  {'PASS' if pred_api == pred_local else 'FAIL'}")
    print(f"Timestamp ref:           {ts_ref.isoformat()}")
    print(f"Input features expected: {len(expected_cols)}")
    if expected_label is not None:
        print(f"Expected label:          {expected_label}")
        print(f"Local matches expected:  {pred_local == expected_label}")
        print(f"API matches expected:    {pred_api == expected_label}")

    if pred_api != pred_local:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
