import argparse
import json
import math
import os
import tempfile
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

STABLE_PATTERN_LABELS = {
    "CPE_normal.csv": "normal",
    "CPE_medium.csv": "medium",
    "CPE_high.csv": "high",
}
TRANSITION_FILE = "CPE_normal_medium.csv"
PROBLEM_TYPE = "normal_vs_active"
CLASS_ORDER = ["normal", "active"]
TASK_NAME = "cpe_profile_detection"
BASE_FEATURE_COLUMNS = [
    "URLLC_Received_thrp_Mbps",
    "URLLC_Sent_thrp_Mbps",
    "URLLC_BytesReceived",
    "URLLC_BytesSent",
]


def transform_labels(labels) -> pd.Series:
    series = pd.Series(labels).astype(str)
    return series.replace({"medium": "active", "high": "active"})


def _configure_mlflow(tracking_uri: str, experiment: str, remote_artifact_location: str = "mlflow-artifacts:/"):
    uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI")
    if not uri:
        raise RuntimeError("MLFLOW tracking URI em falta. Usa --tracking-uri ou define MLFLOW_TRACKING_URI.")

    mlflow.set_tracking_uri(uri)
    effective_uri = mlflow.get_tracking_uri()
    if effective_uri.startswith("sqlite:") or effective_uri.startswith("file:"):
        raise RuntimeError(f"Tracking URI inválido (store local): {effective_uri}. Deveria ser http://<host>:5000")

    client = MlflowClient()
    experiment_obj = client.get_experiment_by_name(experiment)
    if experiment_obj is None:
        experiment_id = client.create_experiment(name=experiment, artifact_location=remote_artifact_location)
        mlflow.set_experiment(experiment)
        print(
            f"[MLflow] tracking_uri={effective_uri} experiment={experiment} "
            f"(created id={experiment_id}, artifact_location={remote_artifact_location})"
        )
        return

    bad_local_artifact = experiment_obj.artifact_location.startswith("file:///mlflow") or experiment_obj.artifact_location.startswith(
        "file:/mlflow"
    )
    if bad_local_artifact:
        raise RuntimeError(
            f"Experiment '{experiment}' has local artifact_location={experiment_obj.artifact_location}, "
            "not writable from host jobs. Recreate with artifact_location='mlflow-artifacts:/'."
        )

    mlflow.set_experiment(experiment)
    print(f"[MLflow] tracking_uri={effective_uri} experiment={experiment} artifact_location={experiment_obj.artifact_location}")


def temporal_split(df: pd.DataFrame, train_frac: float = 0.70, val_frac: float = 0.15):
    n_rows = len(df)
    if n_rows < 3:
        raise ValueError("Need at least 3 rows for train/val/test split.")
    train_end = max(1, int(math.floor(n_rows * train_frac)))
    val_end = max(train_end + 1, int(math.floor(n_rows * (train_frac + val_frac))))
    train_end = min(train_end, n_rows - 2)
    val_end = min(val_end, n_rows - 1)
    return df.iloc[:train_end].copy(), df.iloc[train_end:val_end].copy(), df.iloc[val_end:].copy()


def safe_div(num: float, den: float) -> float:
    den = float(den)
    if abs(den) < 1e-9:
        return 0.0
    return float(num) / den


def series_slope(values: np.ndarray) -> float:
    vals = np.asarray(values, dtype=float)
    if len(vals) < 2:
        return 0.0
    x = np.arange(len(vals), dtype=float)
    return float(np.polyfit(x, vals, deg=1)[0])


def compute_window_features(chunk: pd.DataFrame) -> dict:
    out = {"point_count": int(len(chunk))}

    for col in BASE_FEATURE_COLUMNS:
        vals = pd.to_numeric(chunk[col], errors="coerce").to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        if len(vals) == 0:
            stats = {
                "mean": 0.0,
                "std": 0.0,
                "min": 0.0,
                "max": 0.0,
                "p50": 0.0,
                "p95": 0.0,
                "last": 0.0,
                "delta": 0.0,
                "slope": 0.0,
                "zero_frac": 1.0,
            }
        else:
            stats = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
                "p50": float(np.quantile(vals, 0.50)),
                "p95": float(np.quantile(vals, 0.95)),
                "last": float(vals[-1]),
                "delta": float(vals[-1] - vals[0]),
                "slope": series_slope(vals),
                "zero_frac": float((vals <= 0.0).mean()),
            }
        for stat_name, value in stats.items():
            out[f"{col}_{stat_name}"] = value

    dl_mean = out["URLLC_Received_thrp_Mbps_mean"]
    ul_mean = out["URLLC_Sent_thrp_Mbps_mean"]
    dl_std = out["URLLC_Received_thrp_Mbps_std"]
    ul_std = out["URLLC_Sent_thrp_Mbps_std"]

    out["dl_ul_mean_ratio"] = safe_div(dl_mean, ul_mean)
    out["dl_ul_std_ratio"] = safe_div(dl_std, ul_std)
    out["dl_burstiness"] = safe_div(dl_std, dl_mean)
    out["ul_burstiness"] = safe_div(ul_std, ul_mean)
    out["bytes_dl_ul_ratio"] = safe_div(out["URLLC_BytesReceived_mean"], out["URLLC_BytesSent_mean"])
    return out


def build_windows_for_file(path: Path, label, window_seconds: int, stride_seconds: int, min_points: int) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values("timestamp").reset_index(drop=True)
    start = df["timestamp"].min()
    end = df["timestamp"].max()

    rows = []
    current = start
    while current + pd.Timedelta(seconds=window_seconds) <= end:
        window_end = current + pd.Timedelta(seconds=window_seconds)
        chunk = df[(df["timestamp"] >= current) & (df["timestamp"] < window_end)]
        if len(chunk) >= min_points:
            feats = compute_window_features(chunk)
            feats["window_start"] = current
            feats["window_end"] = window_end
            feats["session_file"] = path.name
            feats["session_id"] = str(chunk["id"].iloc[0])
            feats["label"] = label
            rows.append(feats)
        current = current + pd.Timedelta(seconds=stride_seconds)

    out = pd.DataFrame(rows)
    if out.empty:
        raise RuntimeError(f"No windows generated for {path.name}. Adjust --window-seconds/--stride-seconds/--min-points.")
    return out


def build_dataset(data_dir: Path, window_seconds: int, stride_seconds: int, min_points: int):
    stable_frames = [
        build_windows_for_file(data_dir / filename, label, window_seconds, stride_seconds, min_points)
        for filename, label in STABLE_PATTERN_LABELS.items()
    ]
    transition_df = build_windows_for_file(
        data_dir / TRANSITION_FILE,
        label=None,
        window_seconds=window_seconds,
        stride_seconds=stride_seconds,
        min_points=min_points,
    )
    return stable_frames, transition_df


def split_stable_windows(stable_frames: list[pd.DataFrame], train_frac: float, val_frac: float):
    train_parts = []
    val_parts = []
    test_parts = []
    split_rows = []

    for frame in stable_frames:
        raw_label = str(frame["label"].iloc[0])
        train_df, val_df, test_df = temporal_split(frame.sort_values("window_start"), train_frac=train_frac, val_frac=val_frac)
        train_parts.append(train_df)
        val_parts.append(val_df)
        test_parts.append(test_df)
        split_rows.extend(
            [
                {"label": raw_label, "split": "train", "rows": len(train_df)},
                {"label": raw_label, "split": "val", "rows": len(val_df)},
                {"label": raw_label, "split": "test", "rows": len(test_df)},
            ]
        )

    return (
        pd.concat(train_parts, ignore_index=True),
        pd.concat(val_parts, ignore_index=True),
        pd.concat(test_parts, ignore_index=True),
        pd.DataFrame(split_rows),
    )


def feature_columns(df: pd.DataFrame) -> list[str]:
    excluded = {"window_start", "window_end", "session_file", "session_id", "label"}
    return [col for col in df.columns if col not in excluded and pd.api.types.is_numeric_dtype(df[col])]


def label_to_numeric(labels: pd.Series) -> pd.Series:
    series = pd.Series(labels).astype(str)
    return series.map({"normal": 0.0, "active": 1.0}).astype(float)


def select_feature_columns_by_corr(X_train: pd.DataFrame, y_train: pd.Series, threshold: float) -> tuple[list[str], pd.DataFrame]:
    y_num = label_to_numeric(y_train)
    rows = []
    for col in X_train.columns:
        x = pd.to_numeric(X_train[col], errors="coerce")
        valid = x.notna() & y_num.notna()
        if valid.sum() < 2:
            corr = 0.0
        else:
            xv = x[valid]
            yv = y_num[valid]
            if float(xv.std()) <= 1e-12 or float(yv.std()) <= 1e-12:
                corr = 0.0
            else:
                corr = float(np.corrcoef(xv.to_numpy(dtype=float), yv.to_numpy(dtype=float))[0, 1])
                if not np.isfinite(corr):
                    corr = 0.0
        rows.append({"feature": col, "corr_train": corr, "abs_corr_train": abs(corr)})

    corr_df = pd.DataFrame(rows).sort_values(["abs_corr_train", "feature"], ascending=[False, True]).reset_index(drop=True)
    selected = corr_df.loc[corr_df["abs_corr_train"] >= float(threshold), "feature"].tolist()
    if not selected:
        selected = corr_df.head(1)["feature"].tolist()
    corr_df["selected"] = corr_df["feature"].isin(selected)
    return selected, corr_df


def compact_feature_columns(all_cols: list[str]) -> list[str]:
    selected = []

    if "point_count" in all_cols:
        selected.append("point_count")

    compact_stats = ["mean", "std", "p95", "delta", "slope"]
    for base_col in BASE_FEATURE_COLUMNS:
        for stat in compact_stats:
            feature_name = f"{base_col}_{stat}"
            if feature_name in all_cols:
                selected.append(feature_name)

    derived = [
        "dl_ul_mean_ratio",
        "dl_ul_std_ratio",
        "dl_burstiness",
        "ul_burstiness",
        "bytes_dl_ul_ratio",
    ]
    for feature_name in derived:
        if feature_name in all_cols:
            selected.append(feature_name)

    return selected


def log_dataframe_artifact(df: pd.DataFrame, filename: str, artifact_path: str):
    with tempfile.TemporaryDirectory() as temp_dir:
        output = os.path.join(temp_dir, filename)
        df.to_csv(output, index=False)
        mlflow.log_artifact(output, artifact_path=artifact_path)


def log_json_artifact(payload: dict, filename: str, artifact_path: str):
    with tempfile.TemporaryDirectory() as temp_dir:
        output = os.path.join(temp_dir, filename)
        with open(output, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, default=str)
        mlflow.log_artifact(output, artifact_path=artifact_path)


def log_classification_metrics(prefix: str, y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    mlflow.log_metric(f"{prefix}_accuracy", float(accuracy_score(y_true, y_pred)))
    mlflow.log_metric(f"{prefix}_balanced_accuracy", float(balanced_accuracy_score(y_true, y_pred)))
    mlflow.log_metric(f"{prefix}_macro_f1", float(f1_score(y_true, y_pred, average="macro", zero_division=0)))


def classification_metrics_dict(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def log_report_artifacts(prefix: str, y_true, y_pred):
    report = classification_report(y_true, y_pred, labels=CLASS_ORDER, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=CLASS_ORDER)

    report_rows = []
    for label, stats in report.items():
        if isinstance(stats, dict):
            row = {"label": label}
            row.update({k: float(v) for k, v in stats.items()})
            report_rows.append(row)
    report_df = pd.DataFrame(report_rows)
    cm_df = pd.DataFrame(cm, index=CLASS_ORDER, columns=CLASS_ORDER).reset_index().rename(columns={"index": "true_label"})

    log_dataframe_artifact(report_df, f"{prefix}_classification_report.csv", artifact_path="analysis/classification")
    log_dataframe_artifact(cm_df, f"{prefix}_confusion_matrix.csv", artifact_path="analysis/classification")


class ThroughputThresholdClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, dl_feature: str = "URLLC_Received_thrp_Mbps_mean"):
        self.dl_feature = dl_feature

    def fit(self, X, y):
        frame = pd.DataFrame(X).copy()
        self.feature_names_in_ = np.asarray(list(frame.columns), dtype=object)
        frame["label"] = list(y)
        medians = frame.groupby("label")[self.dl_feature].median().to_dict()
        if not {"normal", "active"}.issubset(medians):
            raise ValueError("Baseline classifier requires both 'normal' and 'active' labels in training data.")
        self.threshold_ = float((medians["normal"] + medians["active"]) / 2.0)
        self.classes_ = np.asarray(CLASS_ORDER)
        return self

    def predict(self, X):
        frame = pd.DataFrame(X)
        vals = pd.to_numeric(frame[self.dl_feature], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        preds = np.full(len(vals), "active", dtype=object)
        preds[vals < self.threshold_] = "normal"
        return preds


def build_model(model_name: str, random_state: int, model_n_jobs: int):
    if model_name == "baseline":
        return ThroughputThresholdClassifier()
    if model_name == "logreg":
        return Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        )
    if model_name == "randomforest":
        return RandomForestClassifier(
            n_estimators=400,
            max_depth=10,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=model_n_jobs,
        )
    if model_name == "hgb":
        return HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_depth=8,
            max_iter=300,
            min_samples_leaf=10,
            random_state=random_state,
        )
    raise ValueError(f"Unsupported model '{model_name}'")


def get_param_space(model_name: str):
    if model_name == "logreg":
        return {"model__C": np.logspace(-2, 2, 12)}
    if model_name == "randomforest":
        return {
            "n_estimators": [200, 300, 400, 600],
            "max_depth": [6, 8, 10, 14, None],
            "min_samples_leaf": [1, 2, 4, 8],
            "max_features": ["sqrt", 0.5, 0.75],
        }
    if model_name == "hgb":
        return {
            "learning_rate": np.linspace(0.03, 0.15, 8),
            "max_depth": [4, 6, 8, 10, None],
            "max_iter": [150, 250, 300, 500],
            "min_samples_leaf": [5, 10, 20, 30],
        }
    raise ValueError(f"No tuning space for model '{model_name}'")


def fit_model(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    tune_models: bool,
    tune_n_iter: int,
    tune_cv_splits: int,
    tune_search_n_jobs: int,
    random_state: int,
    model_n_jobs: int,
):
    estimator = build_model(model_name=model_name, random_state=random_state, model_n_jobs=model_n_jobs)
    fitted = estimator
    tuning_info = {"tuning_enabled": False}
    cv_results = None

    if tune_models and model_name in {"logreg", "randomforest", "hgb"}:
        search = RandomizedSearchCV(
            estimator=estimator,
            param_distributions=get_param_space(model_name),
            n_iter=tune_n_iter,
            scoring="f1_macro",
            cv=TimeSeriesSplit(n_splits=tune_cv_splits),
            n_jobs=tune_search_n_jobs,
            random_state=random_state,
            verbose=0,
        )
        search.fit(X_train, y_train)
        fitted = search.best_estimator_
        tuning_info = {
            "tuning_enabled": True,
            "tuning_n_iter": int(tune_n_iter),
            "tuning_cv_splits": int(tune_cv_splits),
            "cv_best_macro_f1": float(search.best_score_),
            "best_params": {str(k): str(v) for k, v in search.best_params_.items()},
        }
        cv_results = pd.DataFrame(search.cv_results_).sort_values("rank_test_score").head(25)
    else:
        fitted.fit(X_train, y_train)

    if fitted is not estimator or not hasattr(fitted, "classes_"):
        fitted.fit(X_train, y_train)

    return fitted, tuning_info, cv_results


def evaluate_transition(fitted, transition_df: pd.DataFrame, feature_cols: list[str]) -> tuple[pd.DataFrame, dict]:
    transition_eval = transition_df.copy()
    transition_eval["pred_label"] = fitted.predict(transition_eval[feature_cols])
    n_rows = len(transition_eval)
    first = transition_eval.iloc[: max(1, int(n_rows * 0.2))]
    mid = transition_eval.iloc[int(n_rows * 0.4) : int(n_rows * 0.6)]
    last = transition_eval.iloc[int(n_rows * 0.8) :]
    metrics = {
        "transition_first20_normal_frac": float((first["pred_label"] == "normal").mean()),
        "transition_mid20_active_frac": float((mid["pred_label"] == "active").mean()),
        "transition_last20_active_frac": float((last["pred_label"] == "active").mean()),
    }
    return transition_eval, metrics


def train_one_model(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    transition_df: pd.DataFrame,
    tags: dict,
    tune_models: bool,
    tune_n_iter: int,
    tune_cv_splits: int,
    tune_search_n_jobs: int,
    random_state: int,
    model_n_jobs: int,
):
    with mlflow.start_run(run_name=model_name):
        mlflow.set_tags(tags)
        mlflow.log_params(
            {
                "model_name": model_name,
                "problem_type": PROBLEM_TYPE,
                "window_seconds": tags["window_seconds"],
                "stride_seconds": tags["stride_seconds"],
                "transition_file": TRANSITION_FILE,
            }
        )

        fitted, tuning_info, cv_results = fit_model(
            model_name=model_name,
            X_train=X_train,
            y_train=y_train,
            tune_models=tune_models,
            tune_n_iter=tune_n_iter,
            tune_cv_splits=tune_cv_splits,
            tune_search_n_jobs=tune_search_n_jobs,
            random_state=random_state,
            model_n_jobs=model_n_jobs,
        )
        if tuning_info["tuning_enabled"]:
            mlflow.log_params(
                {
                    "tuning_enabled": True,
                    "tuning_n_iter": int(tuning_info["tuning_n_iter"]),
                    "tuning_cv_splits": int(tuning_info["tuning_cv_splits"]),
                    "cv_best_macro_f1": float(tuning_info["cv_best_macro_f1"]),
                }
            )
            mlflow.log_params({f"best_{k}": str(v) for k, v in tuning_info["best_params"].items()})
            log_dataframe_artifact(cv_results, f"{model_name}_cv_results_top25.csv", artifact_path="analysis/tuning")
        else:
            mlflow.log_param("tuning_enabled", False)

        pred_train = fitted.predict(X_train)
        pred_val = fitted.predict(X_val)
        pred_test = fitted.predict(X_test)

        log_classification_metrics("train", y_train, pred_train)
        log_classification_metrics("val", y_val, pred_val)
        log_classification_metrics("test", y_test, pred_test)
        log_report_artifacts("train", y_train, pred_train)
        log_report_artifacts("val", y_val, pred_val)
        log_report_artifacts("test", y_test, pred_test)

        transition_eval, transition_metrics = evaluate_transition(fitted=fitted, transition_df=transition_df, feature_cols=list(X_train.columns))
        mlflow.log_metric("transition_first20_normal_frac", transition_metrics["transition_first20_normal_frac"])
        mlflow.log_metric("transition_mid20_active_frac", transition_metrics["transition_mid20_active_frac"])
        mlflow.log_metric("transition_last20_active_frac", transition_metrics["transition_last20_active_frac"])
        log_dataframe_artifact(
            transition_eval[["window_start", "window_end", "pred_label"]],
            f"{model_name}_transition_predictions.csv",
            artifact_path="analysis/transition",
        )

        mlflow.sklearn.log_model(sk_model=fitted, name="model", step=1)


def parse_models(models_arg: str) -> list[str]:
    models = [model.strip().lower() for model in models_arg.split(",") if model.strip()]
    allowed = {"baseline", "logreg", "randomforest", "hgb"}
    invalid = [model for model in models if model not in allowed]
    if invalid:
        raise ValueError(f"Unsupported models: {invalid}. Allowed: {sorted(allowed)}")
    return models


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, help="Directory containing CPE_*.csv files")
    parser.add_argument("--tracking-uri", type=str, default=None)
    parser.add_argument("--experiment", type=str, default="E1_CPE_Profile_Detection")
    parser.add_argument("--artifact-location", type=str, default="mlflow-artifacts:/")
    parser.add_argument("--site", default="ORANGE")
    parser.add_argument("--window-seconds", type=int, default=60)
    parser.add_argument("--stride-seconds", type=int, default=60)
    parser.add_argument("--min-points", type=int, default=4)
    parser.add_argument("--split-train-frac", type=float, default=0.70)
    parser.add_argument("--split-val-frac", type=float, default=0.15)
    parser.add_argument("--models", default="baseline,logreg,randomforest,hgb")
    parser.add_argument("--tune-models", action="store_true")
    parser.add_argument("--tune-n-iter", type=int, default=15)
    parser.add_argument("--tune-cv-splits", type=int, default=4)
    parser.add_argument("--tune-search-n-jobs", type=int, default=1)
    parser.add_argument("--model-n-jobs", type=int, default=-1)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--feature-selection-method", choices=["none", "corr", "compact_stats"], default="compact_stats")
    parser.add_argument("--feature-corr-threshold", type=float, default=0.4)
    parser.add_argument("--no-mlflow", action="store_true", help="Train and print metrics locally without creating MLflow runs/models")
    args = parser.parse_args()

    if args.window_seconds <= 0 or args.stride_seconds <= 0:
        raise ValueError("--window-seconds and --stride-seconds must be > 0")
    if float(args.split_train_frac) + float(args.split_val_frac) >= 1.0:
        raise ValueError("--split-train-frac + --split-val-frac must be < 1")

    if not args.no_mlflow:
        _configure_mlflow(args.tracking_uri, args.experiment, remote_artifact_location=args.artifact_location)

    stable_frames, transition_df = build_dataset(
        data_dir=Path(args.data_dir),
        window_seconds=int(args.window_seconds),
        stride_seconds=int(args.stride_seconds),
        min_points=int(args.min_points),
    )
    train_df, val_df, test_df, split_summary = split_stable_windows(
        stable_frames=stable_frames,
        train_frac=float(args.split_train_frac),
        val_frac=float(args.split_val_frac),
    )

    cols = feature_columns(train_df)
    X_train = train_df[cols].astype("float64")
    y_train = transform_labels(train_df["label"])
    X_val = val_df[cols].astype("float64")
    y_val = transform_labels(val_df["label"])
    X_test = test_df[cols].astype("float64")
    y_test = transform_labels(test_df["label"])
    transition_X = transition_df[cols].astype("float64")
    transition_df = transition_df.assign(**{col: transition_X[col] for col in cols})

    feature_selection_df = None
    if args.feature_selection_method == "corr":
        selected_cols, feature_selection_df = select_feature_columns_by_corr(
            X_train=X_train,
            y_train=y_train,
            threshold=float(args.feature_corr_threshold),
        )
        cols = selected_cols
        X_train = X_train[cols].copy()
        X_val = X_val[cols].copy()
        X_test = X_test[cols].copy()
        transition_df = transition_df.assign(**{col: transition_df[col] for col in cols})
        print(
            f"[FeatureSelection] method=corr threshold={args.feature_corr_threshold} "
            f"selected_count={len(cols)}"
        )
        print(f"[FeatureSelection] selected_features={cols}")
    elif args.feature_selection_method == "compact_stats":
        cols = compact_feature_columns(cols)
        X_train = X_train[cols].copy()
        X_val = X_val[cols].copy()
        X_test = X_test[cols].copy()
        transition_df = transition_df.assign(**{col: transition_df[col] for col in cols})
        print(f"[FeatureSelection] method=compact_stats selected_count={len(cols)}")
        print(f"[FeatureSelection] selected_features={cols}")

    dataset_summary = {
        "stable_windows_total": int(sum(len(frame) for frame in stable_frames)),
        "transition_windows_total": int(len(transition_df)),
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "feature_count": int(len(cols)),
        "feature_columns": cols,
        "class_order": CLASS_ORDER,
    }

    if not args.no_mlflow:
        with mlflow.start_run(run_name="cpe_window_eda"):
            mlflow.set_tags({"task": TASK_NAME, "analysis": "dataset_summary", "site": args.site})
            mlflow.log_params(
                {
                    "problem_type": PROBLEM_TYPE,
                    "window_seconds": int(args.window_seconds),
                    "stride_seconds": int(args.stride_seconds),
                    "min_points": int(args.min_points),
                    "feature_selection_method": args.feature_selection_method,
                    "feature_corr_threshold": float(args.feature_corr_threshold),
                    "stable_files": ",".join(sorted(STABLE_PATTERN_LABELS.keys())),
                    "transition_file": TRANSITION_FILE,
                }
            )
            log_json_artifact(dataset_summary, "dataset_summary.json", artifact_path="analysis/dataset")
            log_dataframe_artifact(split_summary, "split_summary.csv", artifact_path="analysis/dataset")
            if feature_selection_df is not None:
                log_dataframe_artifact(feature_selection_df, "feature_selection_corr.csv", artifact_path="analysis/dataset")
            train_windows_df = train_df[["window_start", "window_end", "label"] + cols].copy()
            train_windows_df["label_model"] = y_train.values
            log_dataframe_artifact(train_windows_df, "train_windows.csv", artifact_path="analysis/dataset")
            log_dataframe_artifact(transition_df[["window_start", "window_end"] + cols], "transition_windows.csv", artifact_path="analysis/dataset")

    tags = {
        "task": TASK_NAME,
        "problem_type": PROBLEM_TYPE,
        "site": args.site,
        "window_seconds": str(args.window_seconds),
        "stride_seconds": str(args.stride_seconds),
        "feature_set": "window_stats_compact_v1" if args.feature_selection_method == "compact_stats" else "window_stats_v1",
        "feature_selection_method": args.feature_selection_method,
        "feature_corr_threshold": str(args.feature_corr_threshold),
        "class_labels": ",".join(CLASS_ORDER),
        "train_files": ",".join(sorted(STABLE_PATTERN_LABELS.keys())),
        "transition_file": TRANSITION_FILE,
    }

    for model_name in parse_models(args.models):
        print(f"[Train] model={model_name} train_rows={len(X_train)} val_rows={len(X_val)} test_rows={len(X_test)} features={len(cols)}")
        if args.no_mlflow:
            fitted, tuning_info, _ = fit_model(
                model_name=model_name,
                X_train=X_train,
                y_train=y_train,
                tune_models=bool(args.tune_models),
                tune_n_iter=int(args.tune_n_iter),
                tune_cv_splits=int(args.tune_cv_splits),
                tune_search_n_jobs=int(args.tune_search_n_jobs),
                random_state=int(args.random_state),
                model_n_jobs=int(args.model_n_jobs),
            )
            pred_train = fitted.predict(X_train)
            pred_val = fitted.predict(X_val)
            pred_test = fitted.predict(X_test)
            transition_eval, transition_metrics = evaluate_transition(fitted=fitted, transition_df=transition_df, feature_cols=cols)
            print(
                f"[LocalEval] model={model_name} "
                f"train_macro_f1={classification_metrics_dict(y_train, pred_train)['macro_f1']:.4f} "
                f"val_macro_f1={classification_metrics_dict(y_val, pred_val)['macro_f1']:.4f} "
                f"test_macro_f1={classification_metrics_dict(y_test, pred_test)['macro_f1']:.4f} "
                f"test_balanced_accuracy={classification_metrics_dict(y_test, pred_test)['balanced_accuracy']:.4f} "
                f"transition_first20_normal_frac={transition_metrics['transition_first20_normal_frac']:.4f} "
                f"transition_last20_active_frac={transition_metrics['transition_last20_active_frac']:.4f}"
            )
            if tuning_info["tuning_enabled"]:
                print(
                    f"[LocalEval] model={model_name} cv_best_macro_f1={tuning_info['cv_best_macro_f1']:.4f} "
                    f"best_params={tuning_info['best_params']}"
                )
        else:
            train_one_model(
                model_name=model_name,
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                X_test=X_test,
                y_test=y_test,
                transition_df=transition_df,
                tags={**tags, "model_family": model_name},
                tune_models=bool(args.tune_models),
                tune_n_iter=int(args.tune_n_iter),
                tune_cv_splits=int(args.tune_cv_splits),
                tune_search_n_jobs=int(args.tune_search_n_jobs),
                random_state=int(args.random_state),
                model_n_jobs=int(args.model_n_jobs),
            )


if __name__ == "__main__":
    main()
