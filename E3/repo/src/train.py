import os
import argparse
import math
import tempfile
import datetime as dt
import json
from itertools import product
import pandas as pd
import numpy as np

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV, GridSearchCV
from weather_openmeteo import (
    DEFAULT_OPEN_METEO_HOURLY,
    OPEN_METEO_FEATURE_COLUMNS,
    fetch_open_meteo_archive,
    merge_hourly_weather,
    select_relevant_weather_features,
)

# Optional: XGBoost
try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except Exception:
    HAS_XGB = False

# Optional: TensorFlow (for LSTM) - lazy import to avoid side effects on module import.
HAS_TF = None
_TF = None
_MLFLOW_TF = None


def _ensure_tf():
    global HAS_TF, _TF, _MLFLOW_TF
    if HAS_TF is not None:
        return HAS_TF, _TF, _MLFLOW_TF
    try:
        import tensorflow as tf  # type: ignore
        import mlflow.tensorflow as mlflow_tf  # type: ignore
        HAS_TF = True
        _TF = tf
        _MLFLOW_TF = mlflow_tf
    except Exception:
        HAS_TF = False
        _TF = None
        _MLFLOW_TF = None
    return HAS_TF, _TF, _MLFLOW_TF


# ---------------------------
# Utilities
# ---------------------------
def rmse(y_true, y_pred) -> float:
    return float(math.sqrt(mean_squared_error(y_true, y_pred)))

def safe_mape(y_true, y_pred, eps=1e-9) -> float:
    # Avoid division by zero; MAPE is unstable when y_true ~ 0 (night time)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    denom = np.maximum(np.abs(y_true), eps)
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)

def add_time_features(df: pd.DataFrame, ts_col: str) -> pd.DataFrame:
    dt = pd.to_datetime(df[ts_col])
    df["hour"] = dt.dt.hour
    df["dayofweek"] = dt.dt.dayofweek
    df["month"] = dt.dt.month
    return df

def add_lag_features(df: pd.DataFrame, cols, lags):
    for c in cols:
        for l in lags:
            df[f"{c}_lag{l}"] = df[c].shift(l)
    return df

def add_rolling_features(df: pd.DataFrame, col: str, windows):
    for w in windows:
        df[f"{col}_rollmean{w}"] = df[col].rolling(window=w, min_periods=w).mean()
        df[f"{col}_rollstd{w}"] = df[col].rolling(window=w, min_periods=w).std()
    return df

def night_clamp(y_pred, srad, threshold=20.0):
    """
    Forces energy prediction to 0 when irradiance is below threshold.
    """
    y_pred = np.asarray(y_pred).copy()
    srad = np.asarray(srad)
    y_pred[srad <= threshold] = 0.0
    return y_pred

def temporal_split(df: pd.DataFrame, train_frac=0.70, val_frac=0.15):
    n = len(df)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))
    train = df.iloc[:train_end].copy()
    val = df.iloc[train_end:val_end].copy()
    test = df.iloc[val_end:].copy()
    return train, val, test

def sample_param_combinations(search_space: dict, n_samples: int, random_state: int = 42) -> list[dict]:
    keys = list(search_space.keys())
    values = [search_space[k] for k in keys]
    all_combos = [dict(zip(keys, combo)) for combo in product(*values)]
    if len(all_combos) <= n_samples:
        return all_combos
    rng = np.random.default_rng(seed=random_state)
    idx = rng.choice(len(all_combos), size=n_samples, replace=False)
    return [all_combos[i] for i in idx]

def get_param_space(model_family: str, method: str = "random") -> dict:
    if model_family == "randomforest":
        if method == "grid":
            return {
                "model__n_estimators": [300, 500, 700],
                "model__max_depth": [12, 18, 24],
                "model__min_samples_leaf": [1, 2, 4],
                "model__max_features": ["sqrt", 0.8],
            }
        return {
            "model__n_estimators": [200, 300, 500, 700, 900],
            "model__max_depth": [8, 12, 18, 24, None],
            "model__min_samples_leaf": [1, 2, 4, 8],
            "model__max_features": ["sqrt", 0.7, 0.8, 1.0],
        }

    if model_family == "xgboost":
        if method == "grid":
            return {
                "model__n_estimators": [400, 600, 800],
                "model__max_depth": [4, 6, 8],
                "model__learning_rate": [0.03, 0.05, 0.1],
                "model__subsample": [0.8, 1.0],
                "model__colsample_bytree": [0.8, 1.0],
            }
        return {
            "model__n_estimators": [300, 500, 700, 900],
            "model__max_depth": [3, 4, 6, 8],
            "model__learning_rate": [0.02, 0.03, 0.05, 0.1],
            "model__subsample": [0.7, 0.8, 1.0],
            "model__colsample_bytree": [0.7, 0.8, 1.0],
            "model__min_child_weight": [1, 3, 5],
            "model__reg_alpha": [0.0, 0.1],
            "model__reg_lambda": [0.5, 1.0, 2.0],
        }

    if model_family == "hgb":
        if method == "grid":
            return {
                "model__learning_rate": [0.03, 0.05, 0.1],
                "model__max_depth": [4, 8, 12],
                "model__max_iter": [400, 800],
                "model__min_samples_leaf": [10, 20, 40],
                "model__l2_regularization": [0.0, 0.1],
            }
        return {
            "model__learning_rate": [0.02, 0.03, 0.05, 0.1],
            "model__max_depth": [4, 6, 8, 12, None],
            "model__max_iter": [300, 600, 800, 1000],
            "model__min_samples_leaf": [10, 20, 40, 80],
            "model__l2_regularization": [0.0, 0.01, 0.1, 1.0],
        }

    return {}

def log_feature_importance_artifact(model_name: str, fitted_pipe: Pipeline, feature_names: list[str]):
    model = fitted_pipe.named_steps["model"]
    importances = None

    if hasattr(model, "feature_importances_"):
        importances = np.asarray(model.feature_importances_)
    elif hasattr(model, "coef_"):
        coefs = np.asarray(model.coef_)
        if coefs.ndim > 1:
            coefs = coefs.mean(axis=0)
        importances = np.abs(coefs)

    if importances is None or len(importances) != len(feature_names):
        return

    fi = pd.DataFrame({
        "feature": feature_names,
        "importance": importances,
    }).sort_values("importance", ascending=False).reset_index(drop=True)

    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, f"{model_name}_feature_importance.csv")
        fi.to_csv(out, index=False)
        mlflow.log_artifact(out, artifact_path="analysis/feature_importance")

def run_eda_and_log(
    sup: pd.DataFrame,
    feature_cols: list[str],
    horizon_minutes: int,
    common_tags: dict,
):
    with mlflow.start_run(run_name=f"eda_h{horizon_minutes}m"):
        mlflow.set_tags({**common_tags, "analysis": "eda"})
        mlflow.log_param("eda_rows", int(len(sup)))
        mlflow.log_param("eda_n_features", int(len(feature_cols)))

        target_col = "y"
        missing_pct = sup[feature_cols + [target_col]].isna().mean().sort_values(ascending=False) * 100.0
        stats = sup[feature_cols + [target_col]].describe().T.reset_index().rename(columns={"index": "column"})

        corr = (
            sup[feature_cols + [target_col]]
            .corr(numeric_only=True)[target_col]
            .drop(labels=[target_col], errors="ignore")
            .sort_values(ascending=False)
            .reset_index()
        )
        corr.columns = ["feature", "corr_with_target"]

        with tempfile.TemporaryDirectory() as td:
            stats_path = os.path.join(td, f"stats_h{horizon_minutes}m.csv")
            miss_path = os.path.join(td, f"missing_h{horizon_minutes}m.csv")
            corr_path = os.path.join(td, f"corr_target_h{horizon_minutes}m.csv")

            stats.to_csv(stats_path, index=False)
            missing_pct.rename("missing_pct").reset_index().rename(columns={"index": "column"}).to_csv(miss_path, index=False)
            corr.to_csv(corr_path, index=False)

            mlflow.log_artifact(stats_path, artifact_path="analysis/eda")
            mlflow.log_artifact(miss_path, artifact_path="analysis/eda")
            mlflow.log_artifact(corr_path, artifact_path="analysis/eda")


def _log_basic_metrics(prefix: str, y_true, y_pred):
    mlflow.log_metric(f"{prefix}_mae", float(mean_absolute_error(y_true, y_pred)))
    mlflow.log_metric(f"{prefix}_rmse", rmse(y_true, y_pred))
    mlflow.log_metric(f"{prefix}_r2", float(r2_score(y_true, y_pred)))
    # Keep MAPE only as reference (unstable when y ~ 0)
    mlflow.log_metric(f"{prefix}_mape_pct", safe_mape(y_true, y_pred))


def basic_metrics_dict(y_true, y_pred) -> dict:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": rmse(y_true, y_pred),
        "r2": float(r2_score(y_true, y_pred)),
        "mape_pct": safe_mape(y_true, y_pred),
    }


def log_daylight_metrics(
    prefix: str,
    y_true,
    y_pred,
    X_features: pd.DataFrame,
    ts_day_start: int,
    ts_day_end: int,
    srad_threshold: float,
):
    """
    Logs:
      - overall metrics (prefix_*)
      - daylight-only metrics using timestamp hour window (prefix_day_ts_*)
      - daylight-only metrics using irradiance threshold (prefix_day_srad_*)
      - night-only metrics using irradiance threshold (prefix_night_srad_*)
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    # Overall (existing behaviour)
    _log_basic_metrics(prefix, y_true, y_pred)

    # ---------- Daylight by timestamp hour window ----------
    if "hour" in X_features.columns:
        hour = X_features["hour"].to_numpy()
        day_ts_mask = (hour >= ts_day_start) & (hour <= ts_day_end)
        mlflow.log_metric(f"{prefix}_day_ts_frac", float(day_ts_mask.mean()))
        mlflow.log_param("daylight_ts_start_hour", int(ts_day_start))
        mlflow.log_param("daylight_ts_end_hour", int(ts_day_end))

        if day_ts_mask.sum() > 0:
            mlflow.log_metric(f"{prefix}_day_ts_mae", float(mean_absolute_error(y_true[day_ts_mask], y_pred[day_ts_mask])))
            mlflow.log_metric(f"{prefix}_day_ts_rmse", rmse(y_true[day_ts_mask], y_pred[day_ts_mask]))
            mlflow.log_metric(f"{prefix}_day_ts_r2", float(r2_score(y_true[day_ts_mask], y_pred[day_ts_mask])))
        else:
            mlflow.set_tag(f"{prefix}_day_ts_empty", "true")

    # ---------- Daylight/Night by irradiance threshold ----------
    if "srad_w_m2" in X_features.columns:
        srad = X_features["srad_w_m2"].to_numpy()
        day_srad_mask = srad > srad_threshold
        night_srad_mask = ~day_srad_mask

        mlflow.log_metric(f"{prefix}_day_srad_frac", float(day_srad_mask.mean()))
        mlflow.log_param("daylight_srad_threshold", float(srad_threshold))

        if day_srad_mask.sum() > 0:
            mlflow.log_metric(f"{prefix}_day_srad_mae", float(mean_absolute_error(y_true[day_srad_mask], y_pred[day_srad_mask])))
            mlflow.log_metric(f"{prefix}_day_srad_rmse", rmse(y_true[day_srad_mask], y_pred[day_srad_mask]))
            mlflow.log_metric(f"{prefix}_day_srad_r2", float(r2_score(y_true[day_srad_mask], y_pred[day_srad_mask])))
        else:
            mlflow.set_tag(f"{prefix}_day_srad_empty", "true")

        if night_srad_mask.sum() > 0:
            mlflow.log_metric(f"{prefix}_night_srad_mae", float(mean_absolute_error(y_true[night_srad_mask], y_pred[night_srad_mask])))
            mlflow.log_metric(f"{prefix}_night_srad_rmse", rmse(y_true[night_srad_mask], y_pred[night_srad_mask]))
            # R2 at night can be unstable if variance ~ 0; still log for completeness
            mlflow.log_metric(f"{prefix}_night_srad_r2", float(r2_score(y_true[night_srad_mask], y_pred[night_srad_mask])))
        else:
            mlflow.set_tag(f"{prefix}_night_srad_empty", "true")


def daylight_metrics_dict(
    y_true,
    y_pred,
    X_features: pd.DataFrame,
    ts_day_start: int,
    ts_day_end: int,
    srad_threshold: float,
) -> dict:
    out = {}

    if "hour" in X_features.columns:
        hour = X_features["hour"].to_numpy()
        day_ts_mask = (hour >= ts_day_start) & (hour <= ts_day_end)
        out["day_ts_frac"] = float(day_ts_mask.mean())
        if np.any(day_ts_mask):
            out["day_ts_rmse"] = rmse(y_true[day_ts_mask], y_pred[day_ts_mask])
            out["day_ts_r2"] = float(r2_score(y_true[day_ts_mask], y_pred[day_ts_mask]))

    if "srad_w_m2" in X_features.columns:
        srad = X_features["srad_w_m2"].to_numpy()
        day_srad_mask = srad > srad_threshold
        out["day_srad_frac"] = float(day_srad_mask.mean())
        if np.any(day_srad_mask):
            out["day_srad_rmse"] = rmse(y_true[day_srad_mask], y_pred[day_srad_mask])
            out["day_srad_r2"] = float(r2_score(y_true[day_srad_mask], y_pred[day_srad_mask]))

    return out


def fit_classic_model(
    model_family: str,
    estimator,
    X_train,
    y_train,
    tune: bool = False,
    tune_method: str = "random",
    tune_n_iter: int = 20,
    tune_cv_splits: int = 4,
):
    base_pipe = Pipeline(steps=[
        ("preprocess", make_preprocessor(list(X_train.columns))),
        ("model", estimator)
    ])

    pipe = base_pipe
    tuning_info = {"tuning_enabled": False}
    cv_results = None

    if tune and model_family in {"randomforest", "xgboost", "hgb"}:
        search_space = get_param_space(model_family=model_family, method=tune_method)
        tscv = TimeSeriesSplit(n_splits=tune_cv_splits)

        if tune_method == "grid":
            search = GridSearchCV(
                estimator=base_pipe,
                param_grid=search_space,
                scoring="neg_root_mean_squared_error",
                cv=tscv,
                n_jobs=-1,
                verbose=0,
            )
        else:
            search = RandomizedSearchCV(
                estimator=base_pipe,
                param_distributions=search_space,
                n_iter=tune_n_iter,
                scoring="neg_root_mean_squared_error",
                cv=tscv,
                n_jobs=-1,
                random_state=42,
                verbose=0,
            )

        search.fit(X_train, y_train)
        pipe = search.best_estimator_
        tuning_info = {
            "tuning_enabled": True,
            "cv_best_rmse": float(-search.best_score_),
            "best_params": {str(k): str(v) for k, v in search.best_params_.items()},
        }
        cv_results = pd.DataFrame(search.cv_results_).sort_values("rank_test_score").head(30)
    else:
        pipe.fit(X_train, y_train)

    return pipe, tuning_info, cv_results


# ---------------------------
# Data preparation
# ---------------------------
def load_dataset(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = ["timestamp", "e_kwh_5m", "p_ac_system_w", "srad_w_m2", "t_celsius"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df

def build_supervised(df: pd.DataFrame, horizon_steps: int) -> pd.DataFrame:
    df = df.copy()
    df["y"] = df["e_kwh_5m"].shift(-horizon_steps)

    # Time features
    df = add_time_features(df, "timestamp")

    # Lag features
    df = add_lag_features(df, cols=["e_kwh_5m", "p_ac_system_w", "srad_w_m2", "t_celsius"], lags=[1, 2, 12])

    # Rolling features
    df = add_rolling_features(df, col="e_kwh_5m", windows=[3, 6, 12])
    df = add_rolling_features(df, col="p_ac_system_w", windows=[3, 6, 12])

    df = df.dropna().reset_index(drop=True)
    return df

def filter_selected_weather_features(
    feature_cols: list[str],
    selected_weather_raw: list[str],
) -> list[str]:
    selected = set(selected_weather_raw)
    out = []
    for c in feature_cols:
        is_weather_base = c in OPEN_METEO_FEATURE_COLUMNS
        is_weather_lag = any(c.startswith(f"{w}_lag") for w in OPEN_METEO_FEATURE_COLUMNS)
        if is_weather_base:
            if c in selected:
                out.append(c)
            continue
        if is_weather_lag:
            keep = any(c.startswith(f"{w}_lag") for w in selected)
            if keep:
                out.append(c)
            continue
        out.append(c)
    return out


def apply_feature_set(
    feature_cols: list[str],
    feature_set: str,
    selected_weather_raw: list[str],
) -> list[str]:
    feature_set_norm = str(feature_set).strip().lower()
    if feature_set_norm in {"v1", "full"}:
        return list(feature_cols)

    selected_weather = set(selected_weather_raw)

    compact_core = {
        "e_kwh_5m",
        "p_ac_system_w",
        "srad_w_m2",
        "t_celsius",
        "hour",
        "dayofweek",
        "month",
        "e_kwh_5m_lag1",
        "e_kwh_5m_lag2",
        "e_kwh_5m_lag12",
        "p_ac_system_w_lag1",
        "p_ac_system_w_lag2",
        "p_ac_system_w_lag12",
        "e_kwh_5m_rollmean3",
        "e_kwh_5m_rollstd3",
        "e_kwh_5m_rollmean12",
        "e_kwh_5m_rollstd12",
        "p_ac_system_w_rollmean3",
        "p_ac_system_w_rollstd3",
        "p_ac_system_w_rollmean12",
        "p_ac_system_w_rollstd12",
    }
    compact_plus_inv = compact_core | {
        "p_ac_inv1_w",
        "p_ac_inv2_w",
        "p_ac_inv3_w",
    }

    if feature_set_norm == "compact_core":
        base_selected = compact_core
    elif feature_set_norm == "compact_plus_inv":
        base_selected = compact_plus_inv
    else:
        raise ValueError(
            f"Unknown feature set '{feature_set}'. Allowed: v1, full, compact_core, compact_plus_inv"
        )

    keep_ordered = []
    for c in feature_cols:
        if c in base_selected:
            keep_ordered.append(c)
        elif c in selected_weather:
            keep_ordered.append(c)

    if not keep_ordered:
        raise RuntimeError(f"Feature set '{feature_set}' produced an empty feature list.")

    return keep_ordered


def select_global_features(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    feature_cols: list[str],
    threshold: float,
    method: str = "corr_or_importance",
) -> tuple[list[str], pd.DataFrame]:
    """
    Global feature selection applied to ALL features (weather + non-weather),
    using only training split to avoid leakage.
    """
    if threshold <= 0:
        report = pd.DataFrame({
            "feature": feature_cols,
            "abs_corr_train": np.nan,
            "importance_train": np.nan,
            "selected": True,
        })
        return list(feature_cols), report

    corr = X_train.corrwith(y_train).abs().replace([np.inf, -np.inf], np.nan).fillna(0.0)
    importances = pd.Series(0.0, index=X_train.columns)
    if method != "corr_only":
        rf = RandomForestRegressor(
            n_estimators=200,
            random_state=42,
            n_jobs=-1,
        )
        rf.fit(X_train, y_train)
        importances = pd.Series(rf.feature_importances_, index=X_train.columns).fillna(0.0)

    report = pd.DataFrame({
        "feature": feature_cols,
        "abs_corr_train": [float(corr.get(c, 0.0)) for c in feature_cols],
        "importance_train": [float(importances.get(c, 0.0)) for c in feature_cols],
    })

    if method == "corr_only":
        report["selected"] = report["abs_corr_train"] >= float(threshold)
    elif method == "importance_only":
        report["selected"] = report["importance_train"] >= float(threshold)
    else:
        report["selected"] = (
            (report["abs_corr_train"] >= float(threshold))
            | (report["importance_train"] >= float(threshold))
        )

    selected = report.loc[report["selected"], "feature"].tolist()
    if not selected:
        # Safety fallback to avoid empty feature set.
        report["selection_score"] = report[["abs_corr_train", "importance_train"]].max(axis=1)
        selected = report.sort_values("selection_score", ascending=False)["feature"].head(1).tolist()
        report["selected"] = report["feature"].isin(selected)

    # Keep original order from feature_cols
    selected_set = set(selected)
    selected_ordered = [c for c in feature_cols if c in selected_set]
    report = report.sort_values(["selected", "abs_corr_train", "importance_train"], ascending=[False, False, False]).reset_index(drop=True)
    return selected_ordered, report


# ---------------------------
# Models
# ---------------------------
def make_preprocessor(numeric_features):
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]), numeric_features)
        ],
        remainder="drop"
    )

def train_and_log_model(
    model_name: str,
    model_family: str,
    estimator,
    X_train, y_train,
    X_val, y_val,
    X_test, y_test,
    tags: dict,
    registered_model_name: str | None = None,
    daylight_ts_start_hour: int = 6,
    daylight_ts_end_hour: int = 18,
    daylight_srad_threshold: float = 20.0,
    tune: bool = False,
    tune_method: str = "random",
    tune_n_iter: int = 20,
    tune_cv_splits: int = 4,
):
    with mlflow.start_run(run_name=model_name):
        mlflow.set_tags(tags)

        base_pipe = Pipeline(steps=[
            ("preprocess", make_preprocessor(list(X_train.columns))),
            ("model", estimator)
        ])

        pipe = base_pipe
        if tune and model_family in {"randomforest", "xgboost", "hgb"}:
            search_space = get_param_space(model_family=model_family, method=tune_method)
            tscv = TimeSeriesSplit(n_splits=tune_cv_splits)
            mlflow.log_params({
                "tuning_enabled": True,
                "tuning_method": tune_method,
                "tuning_n_iter": int(tune_n_iter),
                "tuning_cv_splits": int(tune_cv_splits),
            })

            if tune_method == "grid":
                search = GridSearchCV(
                    estimator=base_pipe,
                    param_grid=search_space,
                    scoring="neg_root_mean_squared_error",
                    cv=tscv,
                    n_jobs=-1,
                    verbose=0,
                )
            else:
                search = RandomizedSearchCV(
                    estimator=base_pipe,
                    param_distributions=search_space,
                    n_iter=tune_n_iter,
                    scoring="neg_root_mean_squared_error",
                    cv=tscv,
                    n_jobs=-1,
                    random_state=42,
                    verbose=0,
                )

            search.fit(X_train, y_train)
            pipe = search.best_estimator_

            mlflow.log_metric("cv_best_rmse", float(-search.best_score_))
            best_params = {k: str(v) for k, v in search.best_params_.items()}
            mlflow.log_params({f"best_{k}": v for k, v in best_params.items()})

            cv_res = pd.DataFrame(search.cv_results_).sort_values("rank_test_score").head(30)
            with tempfile.TemporaryDirectory() as td:
                cv_path = os.path.join(td, f"{model_name}_cv_results_top30.csv")
                cv_res.to_csv(cv_path, index=False)
                mlflow.log_artifact(cv_path, artifact_path="analysis/tuning")
        else:
            mlflow.log_param("tuning_enabled", False)
            pipe.fit(X_train, y_train)

        pred_val_raw = pipe.predict(X_val)
        pred_test_raw = pipe.predict(X_test)

        pred_val = night_clamp(pred_val_raw, X_val["srad_w_m2"].values, threshold=daylight_srad_threshold)
        pred_test = night_clamp(pred_test_raw, X_test["srad_w_m2"].values, threshold=daylight_srad_threshold)

        # Overall + daylight segmented metrics (timestamp + irradiance)
        log_daylight_metrics(
            prefix="val",
            y_true=y_val, y_pred=pred_val,
            X_features=X_val,
            ts_day_start=daylight_ts_start_hour,
            ts_day_end=daylight_ts_end_hour,
            srad_threshold=daylight_srad_threshold,
        )
        log_daylight_metrics(
            prefix="test",
            y_true=y_test, y_pred=pred_test,
            X_features=X_test,
            ts_day_start=daylight_ts_start_hour,
            ts_day_end=daylight_ts_end_hour,
            srad_threshold=daylight_srad_threshold,
        )

        # Register/log model
        if registered_model_name:
            mlflow.sklearn.log_model(
                sk_model=pipe,
                artifact_path="model",
                registered_model_name=registered_model_name
            )
        else:
            mlflow.sklearn.log_model(sk_model=pipe, artifact_path="model")

        log_feature_importance_artifact(model_name=model_name, fitted_pipe=pipe, feature_names=list(X_train.columns))

def train_and_log_lstm(
    model_name: str,
    X_train, y_train,
    X_val, y_val,
    X_test, y_test,
    tags: dict,
    registered_model_name: str | None = None,
    daylight_ts_start_hour: int = 6,
    daylight_ts_end_hour: int = 18,
    daylight_srad_threshold: float = 20.0,
    epochs: int = 40,
    batch_size: int = 256,
    patience: int = 6,
    tune: bool = False,
    tune_n_iter: int = 12,
):
    has_tf, tf, mlflow_tf = _ensure_tf()
    if not has_tf:
        print("TensorFlow not installed; skipping LSTM runs.")
        return

    with mlflow.start_run(run_name=model_name):
        mlflow.set_tags(tags)
        mlflow.log_params({
            "lstm_epochs": int(epochs),
            "lstm_batch_size": int(batch_size),
            "lstm_patience": int(patience),
            "lstm_timesteps": 1,
            "tuning_enabled": bool(tune),
        })

        imputer = SimpleImputer(strategy="median")
        scaler = StandardScaler()

        X_train_np = scaler.fit_transform(imputer.fit_transform(X_train)).astype(np.float32)
        X_val_np = scaler.transform(imputer.transform(X_val)).astype(np.float32)
        X_test_np = scaler.transform(imputer.transform(X_test)).astype(np.float32)

        y_train_np = np.asarray(y_train, dtype=np.float32)
        y_val_np = np.asarray(y_val, dtype=np.float32)
        y_test_np = np.asarray(y_test, dtype=np.float32)

        X_train_seq = X_train_np.reshape((X_train_np.shape[0], 1, X_train_np.shape[1]))
        X_val_seq = X_val_np.reshape((X_val_np.shape[0], 1, X_val_np.shape[1]))
        X_test_seq = X_test_np.reshape((X_test_np.shape[0], 1, X_test_np.shape[1]))

        trial_space = {
            "units": [32, 64, 96],
            "dropout": [0.1, 0.2, 0.3],
            "dense_units": [16, 32, 64],
            "learning_rate": [1e-4, 3e-4, 1e-3],
            "batch_size": [128, 256, 512],
        }
        if tune:
            trial_configs = sample_param_combinations(trial_space, n_samples=tune_n_iter, random_state=42)
        else:
            trial_configs = [{
                "units": 64,
                "dropout": 0.2,
                "dense_units": 32,
                "learning_rate": 1e-3,
                "batch_size": batch_size,
            }]

        best_trial = None
        best_model = None
        best_history = None
        best_val_rmse = float("inf")
        trial_rows = []

        for idx, cfg in enumerate(trial_configs, start=1):
            tf.keras.utils.set_random_seed(42 + idx)
            model = tf.keras.Sequential([
                tf.keras.layers.Input(shape=(1, X_train_np.shape[1])),
                tf.keras.layers.LSTM(int(cfg["units"])),
                tf.keras.layers.Dropout(float(cfg["dropout"])),
                tf.keras.layers.Dense(int(cfg["dense_units"]), activation="relu"),
                tf.keras.layers.Dense(1),
            ])
            model.compile(
                optimizer=tf.keras.optimizers.Adam(learning_rate=float(cfg["learning_rate"])),
                loss="mse",
                metrics=["mae"],
            )

            callbacks = [
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_loss",
                    patience=patience,
                    restore_best_weights=True,
                )
            ]

            history = model.fit(
                X_train_seq,
                y_train_np,
                validation_data=(X_val_seq, y_val_np),
                epochs=epochs,
                batch_size=int(cfg["batch_size"]),
                verbose=0,
                callbacks=callbacks,
            )

            pred_val_trial = model.predict(X_val_seq, verbose=0).reshape(-1)
            pred_val_trial = night_clamp(pred_val_trial, X_val["srad_w_m2"].values, threshold=daylight_srad_threshold)
            val_rmse_trial = rmse(y_val_np, pred_val_trial)
            trial_rows.append({
                "trial_idx": idx,
                **cfg,
                "val_rmse": float(val_rmse_trial),
            })

            if val_rmse_trial < best_val_rmse:
                best_val_rmse = val_rmse_trial
                best_model = model
                best_trial = cfg
                best_history = history

        model = best_model
        history = best_history
        mlflow.log_metric("lstm_best_trial_val_rmse", float(best_val_rmse))
        if best_trial:
            mlflow.log_params({f"best_trial_{k}": v for k, v in best_trial.items()})
        if trial_rows:
            with tempfile.TemporaryDirectory() as td:
                trial_path = os.path.join(td, f"{model_name}_trial_summary.csv")
                pd.DataFrame(trial_rows).sort_values("val_rmse").to_csv(trial_path, index=False)
                mlflow.log_artifact(trial_path, artifact_path="analysis/lstm")

        pred_val_raw = model.predict(X_val_seq, verbose=0).reshape(-1)
        pred_test_raw = model.predict(X_test_seq, verbose=0).reshape(-1)

        pred_val = night_clamp(pred_val_raw, X_val["srad_w_m2"].values, threshold=daylight_srad_threshold)
        pred_test = night_clamp(pred_test_raw, X_test["srad_w_m2"].values, threshold=daylight_srad_threshold)

        log_daylight_metrics(
            prefix="val",
            y_true=y_val, y_pred=pred_val,
            X_features=X_val,
            ts_day_start=daylight_ts_start_hour,
            ts_day_end=daylight_ts_end_hour,
            srad_threshold=daylight_srad_threshold,
        )
        log_daylight_metrics(
            prefix="test",
            y_true=y_test, y_pred=pred_test,
            X_features=X_test,
            ts_day_start=daylight_ts_start_hour,
            ts_day_end=daylight_ts_end_hour,
            srad_threshold=daylight_srad_threshold,
        )

        with tempfile.TemporaryDirectory() as td:
            hist_path = os.path.join(td, f"{model_name}_history.csv")
            pd.DataFrame(history.history).to_csv(hist_path, index=False)
            mlflow.log_artifact(hist_path, artifact_path="analysis/lstm")

        try:
            if registered_model_name:
                mlflow_tf.log_model(model, artifact_path="model", registered_model_name=registered_model_name)
            else:
                mlflow_tf.log_model(model, artifact_path="model")
        except Exception as exc:
            mlflow.set_tag("lstm_model_log_error", str(exc))

def parse_models(models_arg: str) -> list[str]:
    alias = {
        "baseline": "baseline",
        "xgboost": "xgboost",
        "randomforest": "randomforest",
        "random_forest": "randomforest",
        "hgb": "hgb",
        "histgb": "hgb",
        "histgradientboosting": "hgb",
        "lstm": "lstm",
    }
    out = []
    for raw in (x.strip().lower() for x in models_arg.split(",")):
        if not raw:
            continue
        if raw not in alias:
            raise ValueError(f"Unknown model '{raw}'. Allowed: {sorted(alias.keys())}")
        name = alias[raw]
        if name not in out:
            out.append(name)
    if not out:
        raise ValueError("No models selected. Use --models baseline,xgboost,...")
    return out

def load_site_geo_from_metadata(metadata_path: str) -> tuple[float | None, float | None, str | None]:
    if not metadata_path:
        return None, None, None
    path = os.path.expanduser(metadata_path)
    if not os.path.isabs(path):
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        path = os.path.abspath(os.path.join(base_dir, path))
    if not os.path.exists(path):
        return None, None, None
    try:
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        loc = obj.get("solar_park", {}).get("location", {})
        lat = loc.get("latitude", None)
        lon = loc.get("longitude", None)
        tz = loc.get("timezone", None)
        lat = float(lat) if lat is not None else None
        lon = float(lon) if lon is not None else None
        tz = str(tz) if tz else None
        return lat, lon, tz
    except Exception:
        return None, None, None

def _configure_mlflow(tracking_uri: str, experiment: str, remote_artifact_location: str = "mlflow-artifacts:/"):
    # tracking_uri tem prioridade: CLI > ENV > erro
    uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI")
    if not uri:
        raise RuntimeError("MLFLOW tracking URI em falta. Usa --tracking-uri ou define MLFLOW_TRACKING_URI.")

    mlflow.set_tracking_uri(uri)

    # sanity check: não aceites sqlite/file local por acidente
    eff = mlflow.get_tracking_uri()
    if eff.startswith("sqlite:") or eff.startswith("file:"):
        raise RuntimeError(
            f"Tracking URI inválido (estás a usar store local): {eff}. "
            f"Deveria ser http://<host>:5000"
        )

    client = MlflowClient()
    exp = client.get_experiment_by_name(experiment)
    if exp is None:
        exp_id = client.create_experiment(
            name=experiment,
            artifact_location=remote_artifact_location,
        )
        mlflow.set_experiment(experiment)
        print(
            f"[MLflow] tracking_uri={eff} experiment={experiment} "
            f"(created id={exp_id}, artifact_location={remote_artifact_location})"
        )
        return

    bad_local_artifact = exp.artifact_location.startswith("file:///mlflow") or exp.artifact_location.startswith("file:/mlflow")
    if bad_local_artifact:
        raise RuntimeError(
            f"Experiment '{experiment}' has local artifact_location={exp.artifact_location}, "
            "which is not writable from host training jobs. "
            "Use a new experiment name or delete/recreate this experiment with artifact_location='mlflow-artifacts:/'."
        )

    mlflow.set_experiment(experiment)
    print(f"[MLflow] tracking_uri={eff} experiment={experiment} artifact_location={exp.artifact_location}")
def main():
    
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Path to CSV with SIMTEL data")
    ap.add_argument("--tracking-uri", type=str, default=None)
    ap.add_argument("--experiment", type=str, required=True)
    ap.add_argument("--site", default="GSY8B")
    ap.add_argument("--target", default="e_kwh_5m")
    ap.add_argument("--horizons", default="1,2,12,60", help="Comma-separated horizon steps in 5-min units")
    ap.add_argument("--models", default="baseline,xgboost,randomforest,hgb", help="Comma-separated list: baseline,xgboost,randomforest,hgb,lstm")
    ap.add_argument(
        "--feature-set",
        default="compact_plus_inv",
        choices=["v1", "full", "compact_core", "compact_plus_inv"],
        help="Feature subset strategy. 'v1/full' keeps the current full vector; compact_* keeps a smaller operational subset.",
    )
    ap.add_argument("--run-eda", action="store_true", help="Log exploratory analysis artifacts to MLflow")
    ap.add_argument("--lstm-epochs", type=int, default=40)
    ap.add_argument("--lstm-batch-size", type=int, default=256)
    ap.add_argument("--lstm-patience", type=int, default=6)
    ap.add_argument("--tune-models", action="store_true", help="Enable hyperparameter tuning for selected models")
    ap.add_argument("--tune-method", type=str, default="random", choices=["random", "grid"])
    ap.add_argument("--tune-n-iter", type=int, default=20, help="Max trials for random search and LSTM tuning")
    ap.add_argument("--tune-cv-splits", type=int, default=4, help="TimeSeriesSplit folds for tree model tuning")
    ap.add_argument("--weather-enable", action="store_true", help="Enrich dataset with Open-Meteo historical weather")
    ap.add_argument("--weather-lat", type=float, default=None, help="Site latitude for Open-Meteo")
    ap.add_argument("--weather-lon", type=float, default=None, help="Site longitude for Open-Meteo")
    ap.add_argument("--weather-timezone", type=str, default="UTC", help="Timezone for Open-Meteo hourly series")
    ap.add_argument("--weather-hourly-vars", type=str, default=",".join(DEFAULT_OPEN_METEO_HOURLY), help="Open-Meteo hourly variables")
    ap.add_argument("--weather-min-abs-corr", type=float, default=0.05, help="Min absolute correlation with target to keep weather feature")
    ap.add_argument("--weather-max-features", type=int, default=6, help="Maximum number of weather features selected")
    ap.add_argument("--weather-required", action="store_true", help="Fail if weather enrichment cannot run")
    ap.add_argument("--site-metadata", type=str, default="data/raw/1YearHistoricalData/solar_park_metadata.json", help="Path to site metadata JSON (lat/lon/timezone fallback)")
    ap.add_argument("--artifact-location", type=str, default="mlflow-artifacts:/", help="Artifact location used when creating a new experiment")
    ap.add_argument("--global-feature-threshold", type=float, default=0.0, help="Global threshold for feature filtering over all features (weather + non-weather). Set 0.4 for stricter filtering.")
    ap.add_argument("--global-feature-method", type=str, default="corr_or_importance", choices=["corr_or_importance", "corr_only", "importance_only"], help="How to apply global threshold to all features.")
    ap.add_argument("--no-mlflow", action="store_true", help="Train and print metrics locally without creating MLflow runs/models")

    # Daylight parameters
    ap.add_argument("--daylight-ts-start-hour", type=int, default=6, help="Start hour (inclusive) for timestamp-based daylight")
    ap.add_argument("--daylight-ts-end-hour", type=int, default=18, help="End hour (inclusive) for timestamp-based daylight")
    ap.add_argument("--daylight-srad-threshold", type=float, default=20.0, help="Threshold for srad_w_m2 to consider daylight")

    args = ap.parse_args()
    horizons = [int(x.strip()) for x in args.horizons.split(",") if x.strip()]
    selected_models = parse_models(args.models)

    if "lstm" in selected_models and len(selected_models) > 1:
        raise RuntimeError(
            "LSTM must run separately. Use --models lstm in one execution, "
            "and run tree/baseline models in another execution."
        )

    if not args.no_mlflow:
        _configure_mlflow(args.tracking_uri, args.experiment, remote_artifact_location=args.artifact_location)
        mlflow.sklearn.autolog(
            log_input_examples=False,
            log_model_signatures=True
        )

    # Load data
    df = load_dataset(args.data)
    weather_cols_in_df = []
    weather_hourly_vars = [x.strip() for x in args.weather_hourly_vars.split(",") if x.strip()]

    if args.weather_enable:
        if args.weather_lat is None or args.weather_lon is None:
            auto_lat, auto_lon, auto_tz = load_site_geo_from_metadata(args.site_metadata)
            if auto_lat is not None and auto_lon is not None:
                args.weather_lat = auto_lat
                args.weather_lon = auto_lon
                if args.weather_timezone == "UTC" and auto_tz:
                    args.weather_timezone = auto_tz
                print(
                    f"[Weather] Using metadata geolocation from {args.site_metadata}: "
                    f"lat={args.weather_lat}, lon={args.weather_lon}, tz={args.weather_timezone}"
                )
        if args.weather_lat is None or args.weather_lon is None:
            if args.weather_required:
                raise RuntimeError("--weather-enable requires --weather-lat and --weather-lon.")
            print("[Weather] Skipping weather enrichment: missing --weather-lat/--weather-lon.")
        else:
            try:
                start_date = pd.to_datetime(df["timestamp"]).min().date() - dt.timedelta(days=1)
                end_date = pd.to_datetime(df["timestamp"]).max().date() + dt.timedelta(days=1)
                wx = fetch_open_meteo_archive(
                    latitude=float(args.weather_lat),
                    longitude=float(args.weather_lon),
                    start_date=start_date,
                    end_date=end_date,
                    hourly_vars=weather_hourly_vars,
                    timezone=args.weather_timezone,
                )
                df = merge_hourly_weather(df=df, weather_df=wx, ts_col="timestamp")
                weather_cols_in_df = [c for c in OPEN_METEO_FEATURE_COLUMNS if c in df.columns]
                print(f"[Weather] Enriched dataset with {len(weather_cols_in_df)} columns: {weather_cols_in_df}")
            except Exception as exc:
                if args.weather_required:
                    raise
                print(f"[Weather] Weather enrichment failed; continuing without external weather. Error={exc!r}")

    for h in horizons:
        horizon_minutes = 5 * h

        sup = build_supervised(df, horizon_steps=h)
        selected_weather_raw = []
        weather_report = pd.DataFrame()

        if args.weather_enable and weather_cols_in_df:
            selected_weather_raw, weather_report = select_relevant_weather_features(
                sup=sup,
                weather_cols=weather_cols_in_df,
                target_col="y",
                min_abs_corr=args.weather_min_abs_corr,
                max_features=args.weather_max_features,
            )
            print(f"[Weather] h={horizon_minutes}m selected weather features: {selected_weather_raw}")

        feature_cols = [c for c in sup.columns if c not in ["timestamp", "system_key", "y"]]
        feature_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(sup[c])]
        if args.weather_enable and weather_cols_in_df:
            feature_cols = filter_selected_weather_features(feature_cols, selected_weather_raw)
        feature_cols = apply_feature_set(
            feature_cols=feature_cols,
            feature_set=args.feature_set,
            selected_weather_raw=selected_weather_raw,
        )

        X = sup[feature_cols].copy()
        y = sup["y"].copy()

        # ---- IMPORTANT: avoid MLflow integer schema issues
        X = X.astype("float64")

        train_df, val_df, test_df = temporal_split(pd.concat([X, y], axis=1))

        X_train, y_train = train_df[feature_cols], train_df["y"]
        X_val, y_val = val_df[feature_cols], val_df["y"]
        X_test, y_test = test_df[feature_cols], test_df["y"]

        global_feature_report = pd.DataFrame()
        if args.global_feature_threshold > 0:
            selected_global_features, global_feature_report = select_global_features(
                X_train=X_train,
                y_train=y_train,
                feature_cols=feature_cols,
                threshold=float(args.global_feature_threshold),
                method=args.global_feature_method,
            )
            feature_cols = selected_global_features
            X_train = X_train[feature_cols]
            X_val = X_val[feature_cols]
            X_test = X_test[feature_cols]

        common_tags = {
            "site": args.site,
            "target": args.target,
            "horizon_steps": str(h),
            "horizon_minutes": str(horizon_minutes),
            "feature_set": args.feature_set,
            "split": "temporal_70_15_15",
            "weather_enabled": str(bool(args.weather_enable and weather_cols_in_df)),
            "weather_selected_count": str(len(selected_weather_raw)),
            "weather_selected_features": ",".join(selected_weather_raw) if selected_weather_raw else "none",
            "feature_count": str(len(feature_cols)),
            "global_feature_threshold": str(args.global_feature_threshold),
            "global_feature_method": args.global_feature_method,
        }

        print(f"[Features] h={horizon_minutes}m features_used_count={len(feature_cols)}")
        print(f"[Features] h={horizon_minutes}m features_used={feature_cols}")

        if args.run_eda and not args.no_mlflow:
            run_eda_and_log(
                sup=sup,
                feature_cols=feature_cols,
                horizon_minutes=horizon_minutes,
                common_tags=common_tags,
            )
            if not weather_report.empty:
                with mlflow.start_run(run_name=f"weather_selection_h{horizon_minutes}m"):
                    mlflow.set_tags({**common_tags, "analysis": "weather_selection"})
                    mlflow.log_param("weather_min_abs_corr", float(args.weather_min_abs_corr))
                    mlflow.log_param("weather_max_features", int(args.weather_max_features))
                    mlflow.log_param("weather_hourly_vars", ",".join(weather_hourly_vars))
                    with tempfile.TemporaryDirectory() as td:
                        p = os.path.join(td, f"weather_selection_h{horizon_minutes}m.csv")
                        weather_report.to_csv(p, index=False)
                        mlflow.log_artifact(p, artifact_path="analysis/weather")
            if not global_feature_report.empty:
                with mlflow.start_run(run_name=f"global_feature_selection_h{horizon_minutes}m"):
                    mlflow.set_tags({**common_tags, "analysis": "global_feature_selection"})
                    mlflow.log_param("global_feature_threshold", float(args.global_feature_threshold))
                    mlflow.log_param("global_feature_method", args.global_feature_method)
                    with tempfile.TemporaryDirectory() as td:
                        p = os.path.join(td, f"global_feature_selection_h{horizon_minutes}m.csv")
                        global_feature_report.to_csv(p, index=False)
                        mlflow.log_artifact(p, artifact_path="analysis/feature_selection")

        if args.no_mlflow:
            family_to_estimator = []
            if "baseline" in selected_models:
                family_to_estimator.append(("baseline", DummyRegressor(strategy="mean")))
            if "xgboost" in selected_models:
                if HAS_XGB:
                    family_to_estimator.append((
                        "xgboost",
                        XGBRegressor(
                            n_estimators=600,
                            max_depth=6,
                            learning_rate=0.05,
                            subsample=0.8,
                            colsample_bytree=0.8,
                            reg_alpha=0.0,
                            reg_lambda=1.0,
                            random_state=42,
                            n_jobs=-1,
                        ),
                    ))
                else:
                    print("XGBoost not installed; skipping XGBoost runs.")
            if "randomforest" in selected_models:
                family_to_estimator.append((
                    "randomforest",
                    RandomForestRegressor(
                        n_estimators=500,
                        max_depth=18,
                        min_samples_leaf=2,
                        max_features=0.8,
                        random_state=42,
                        n_jobs=-1,
                    ),
                ))
            if "hgb" in selected_models:
                family_to_estimator.append((
                    "hgb",
                    HistGradientBoostingRegressor(
                        learning_rate=0.05,
                        max_depth=8,
                        max_iter=800,
                        min_samples_leaf=20,
                        l2_regularization=0.1,
                        random_state=42,
                    ),
                ))
            if "lstm" in selected_models:
                print("LSTM local no-MLflow mode is not supported; skipping LSTM.")

            for model_family, estimator in family_to_estimator:
                fitted, tuning_info, _ = fit_classic_model(
                    model_family=model_family,
                    estimator=estimator,
                    X_train=X_train,
                    y_train=y_train,
                    tune=args.tune_models,
                    tune_method=args.tune_method,
                    tune_n_iter=args.tune_n_iter,
                    tune_cv_splits=args.tune_cv_splits,
                )
                pred_train_raw = fitted.predict(X_train)
                pred_val_raw = fitted.predict(X_val)
                pred_test_raw = fitted.predict(X_test)

                pred_train = night_clamp(pred_train_raw, X_train["srad_w_m2"].values, threshold=args.daylight_srad_threshold)
                pred_val = night_clamp(pred_val_raw, X_val["srad_w_m2"].values, threshold=args.daylight_srad_threshold)
                pred_test = night_clamp(pred_test_raw, X_test["srad_w_m2"].values, threshold=args.daylight_srad_threshold)

                train_metrics = basic_metrics_dict(y_train, pred_train)
                val_metrics = basic_metrics_dict(y_val, pred_val)
                test_metrics = basic_metrics_dict(y_test, pred_test)
                val_day = daylight_metrics_dict(
                    y_true=y_val,
                    y_pred=pred_val,
                    X_features=X_val,
                    ts_day_start=args.daylight_ts_start_hour,
                    ts_day_end=args.daylight_ts_end_hour,
                    srad_threshold=args.daylight_srad_threshold,
                )
                test_day = daylight_metrics_dict(
                    y_true=y_test,
                    y_pred=pred_test,
                    X_features=X_test,
                    ts_day_start=args.daylight_ts_start_hour,
                    ts_day_end=args.daylight_ts_end_hour,
                    srad_threshold=args.daylight_srad_threshold,
                )

                print(
                    f"[LocalEval] h={horizon_minutes}m model={model_family} features={len(feature_cols)} "
                    f"train_rmse={train_metrics['rmse']:.4f} "
                    f"val_rmse={val_metrics['rmse']:.4f} "
                    f"test_rmse={test_metrics['rmse']:.4f} "
                    f"test_r2={test_metrics['r2']:.4f} "
                    f"val_day_srad_rmse={val_day.get('day_srad_rmse', float('nan')):.4f} "
                    f"test_day_srad_rmse={test_day.get('day_srad_rmse', float('nan')):.4f}"
                )
                if tuning_info.get("tuning_enabled"):
                    print(
                        f"[LocalEval] h={horizon_minutes}m model={model_family} "
                        f"cv_best_rmse={tuning_info['cv_best_rmse']:.4f} "
                        f"best_params={tuning_info['best_params']}"
                    )
            continue

        # Baseline
        if "baseline" in selected_models:
            reg_name_baseline = f"E3_{args.site}_{args.target}_h{horizon_minutes:03d}m_baseline"
            train_and_log_model(
                model_name=f"baseline_h{horizon_minutes}m",
                model_family="baseline",
                estimator=DummyRegressor(strategy="mean"),
                X_train=X_train, y_train=y_train,
                X_val=X_val, y_val=y_val,
                X_test=X_test, y_test=y_test,
                tags={**common_tags, "model_family": "baseline"},
                registered_model_name=reg_name_baseline,
                daylight_ts_start_hour=args.daylight_ts_start_hour,
                daylight_ts_end_hour=args.daylight_ts_end_hour,
                daylight_srad_threshold=args.daylight_srad_threshold,
                tune=False,
            )

        # XGBoost
        if "xgboost" in selected_models:
            if HAS_XGB:
                reg_name_xgb = f"E3_{args.site}_{args.target}_h{horizon_minutes:03d}m_xgboost"
                xgb = XGBRegressor(
                    n_estimators=600,
                    max_depth=6,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_alpha=0.0,
                    reg_lambda=1.0,
                    random_state=42,
                    n_jobs=-1
                )
                train_and_log_model(
                    model_name=f"xgboost_h{horizon_minutes}m",
                    model_family="xgboost",
                    estimator=xgb,
                    X_train=X_train, y_train=y_train,
                    X_val=X_val, y_val=y_val,
                    X_test=X_test, y_test=y_test,
                    tags={**common_tags, "model_family": "xgboost"},
                    registered_model_name=reg_name_xgb,
                    daylight_ts_start_hour=args.daylight_ts_start_hour,
                    daylight_ts_end_hour=args.daylight_ts_end_hour,
                    daylight_srad_threshold=args.daylight_srad_threshold,
                    tune=args.tune_models,
                    tune_method=args.tune_method,
                    tune_n_iter=args.tune_n_iter,
                    tune_cv_splits=args.tune_cv_splits,
                )
            else:
                print("XGBoost not installed; skipping XGBoost runs.")

        if "randomforest" in selected_models:
            reg_name_rf = f"E3_{args.site}_{args.target}_h{horizon_minutes:03d}m_randomforest"
            rf = RandomForestRegressor(
                n_estimators=500,
                max_depth=18,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1,
            )
            train_and_log_model(
                model_name=f"randomforest_h{horizon_minutes}m",
                model_family="randomforest",
                estimator=rf,
                X_train=X_train, y_train=y_train,
                X_val=X_val, y_val=y_val,
                X_test=X_test, y_test=y_test,
                tags={**common_tags, "model_family": "randomforest"},
                registered_model_name=reg_name_rf,
                daylight_ts_start_hour=args.daylight_ts_start_hour,
                daylight_ts_end_hour=args.daylight_ts_end_hour,
                daylight_srad_threshold=args.daylight_srad_threshold,
                tune=args.tune_models,
                tune_method=args.tune_method,
                tune_n_iter=args.tune_n_iter,
                tune_cv_splits=args.tune_cv_splits,
            )

        if "hgb" in selected_models:
            reg_name_hgb = f"E3_{args.site}_{args.target}_h{horizon_minutes:03d}m_hgb"
            hgb = HistGradientBoostingRegressor(
                learning_rate=0.05,
                max_depth=8,
                max_iter=800,
                min_samples_leaf=20,
                random_state=42,
            )
            train_and_log_model(
                model_name=f"hgb_h{horizon_minutes}m",
                model_family="hgb",
                estimator=hgb,
                X_train=X_train, y_train=y_train,
                X_val=X_val, y_val=y_val,
                X_test=X_test, y_test=y_test,
                tags={**common_tags, "model_family": "histgradientboosting"},
                registered_model_name=reg_name_hgb,
                daylight_ts_start_hour=args.daylight_ts_start_hour,
                daylight_ts_end_hour=args.daylight_ts_end_hour,
                daylight_srad_threshold=args.daylight_srad_threshold,
                tune=args.tune_models,
                tune_method=args.tune_method,
                tune_n_iter=args.tune_n_iter,
                tune_cv_splits=args.tune_cv_splits,
            )

        if "lstm" in selected_models:
            reg_name_lstm = f"E3_{args.site}_{args.target}_h{horizon_minutes:03d}m_lstm"
            train_and_log_lstm(
                model_name=f"lstm_h{horizon_minutes}m",
                X_train=X_train, y_train=y_train,
                X_val=X_val, y_val=y_val,
                X_test=X_test, y_test=y_test,
                tags={**common_tags, "model_family": "lstm"},
                registered_model_name=reg_name_lstm,
                daylight_ts_start_hour=args.daylight_ts_start_hour,
                daylight_ts_end_hour=args.daylight_ts_end_hour,
                daylight_srad_threshold=args.daylight_srad_threshold,
                epochs=args.lstm_epochs,
                batch_size=args.lstm_batch_size,
                patience=args.lstm_patience,
                tune=args.tune_models,
                tune_n_iter=args.tune_n_iter,
            )


if __name__ == "__main__":
    main()
