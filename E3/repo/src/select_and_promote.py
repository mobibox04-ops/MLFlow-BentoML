import argparse
import math
from typing import Dict, List, Optional, Tuple

import mlflow
from mlflow.tracking import MlflowClient


EPS = 1e-12
OPEN_METEO_FEATURE_COLUMNS = {
    "meteo_temperature_2m_c",
    "meteo_relative_humidity_2m_pct",
    "meteo_precipitation_mm",
    "meteo_wind_speed_10m_ms",
}


def parse_horizons(s: str) -> List[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def safe_float(x, default=None):
    try:
        if x is None:
            return default
        return float(x)
    except Exception:
        return default


def get_experiment_id(client: MlflowClient, experiment_name: str) -> str:
    exp = client.get_experiment_by_name(experiment_name)
    if exp is None:
        raise RuntimeError(f"Experiment not found: {experiment_name}")
    return exp.experiment_id


def compute_overfit_gap(
    train_rmse: float,
    val_rmse: float,
    train_r2: Optional[float],
    val_r2: Optional[float],
    beta_r2: float,
) -> float:
    # RMSE gap: only penalize if validation is worse than training (typical overfit sign)
    gap_rmse = max(0.0, (val_rmse - train_rmse) / max(val_rmse, EPS))

    gap_r2 = 0.0
    if train_r2 is not None and val_r2 is not None:
        gap_r2 = max(0.0, train_r2 - val_r2)

    return gap_rmse + beta_r2 * gap_r2


def candidate_score(
    val_day_srad_rmse: float,
    overfit_gap: float,
    alpha: float,
) -> float:
    return val_day_srad_rmse * (1.0 + alpha * overfit_gap)


def search_candidate_runs(
    client: MlflowClient,
    experiment_id: str,
    horizon_minutes: int,
    model_families: Optional[List[str]] = None,
    required_feature_set: Optional[str] = None,
) -> List[mlflow.entities.Run]:
    # Pull recent runs and filter in Python for backend-agnostic behavior.
    # Some backends/versions are strict with tag filter syntax.
    filter_string = ""
    runs = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string=filter_string,
        order_by=["attributes.start_time DESC"],
        max_results=5000,
    )
    allowed = set(model_families or [])
    out: List[mlflow.entities.Run] = []
    for r in runs:
        if str(r.info.status).upper() != "FINISHED":
            continue
        hm_raw = str(r.data.tags.get("horizon_minutes", "")).strip().lower()
        if hm_raw.endswith("m"):
            hm_raw = hm_raw[:-1]
        try:
            hm = int(float(hm_raw))
        except Exception:
            continue
        if hm != int(horizon_minutes):
            continue

        family_raw = str(r.data.tags.get("model_family", "")).strip().lower()
        family_norm = "hgb" if family_raw == "histgradientboosting" else family_raw
        if allowed and family_norm not in allowed:
            continue
        if required_feature_set:
            run_feature_set = str(r.data.tags.get("feature_set", "")).strip().lower()
            if run_feature_set != str(required_feature_set).strip().lower():
                continue
        out.append(r)
    return out


def pick_best_run(
    runs: List[mlflow.entities.Run],
    alpha: float,
    beta_r2: float,
    max_gap: Optional[float],
) -> Tuple[mlflow.entities.Run, Dict[str, float]]:
    """
    Selects best run using:
      - primary: val_day_srad_rmse (lower is better)
      - penalty: overfit_gap computed from train/val metrics
    """
    best = None
    best_score = math.inf
    best_info = {}

    for r in runs:
        m = r.data.metrics

        val_day = safe_float(m.get("val_day_srad_rmse"))
        if val_day is None:
            continue  # skip runs without daylight metric

        val_rmse = safe_float(m.get("val_rmse"))
        test_rmse = safe_float(m.get("test_rmse"))
        if val_rmse is None or test_rmse is None:
            continue

        train_rmse = safe_float(m.get("training_root_mean_squared_error"), default=val_rmse)
        train_r2 = safe_float(m.get("training_r2_score"), default=None)
        val_r2 = safe_float(m.get("val_r2"), default=None)
        test_r2 = safe_float(m.get("test_r2"), default=None)

        # Penalize when test degrades vs validation (primary anti-overfit signal)
        gap_val_test = max(0.0, (test_rmse - val_rmse) / max(test_rmse, EPS))
        # Keep original train/val gap as secondary signal when available
        gap_train_val = compute_overfit_gap(train_rmse, val_rmse, train_r2, val_r2, beta_r2=beta_r2)
        gap = gap_val_test + 0.5 * gap_train_val

        # Optional hard reject if gap is too large
        if max_gap is not None and gap > max_gap:
            continue

        score = candidate_score(val_day, gap, alpha=alpha)
        family = str(r.data.tags.get("model_family", "unknown"))
        horizon = safe_float(r.data.tags.get("horizon_minutes"), default=None)
        if horizon is None:
            continue

        if score < best_score:
            best = r
            best_score = score
            best_info = {
                "score": float(score),
                "model_family": family,
                "horizon_minutes": int(horizon),
                "val_day_srad_rmse": float(val_day),
                "test_rmse": float(test_rmse),
                "train_rmse": float(train_rmse),
                "val_rmse": float(val_rmse),
                "test_r2": float(test_r2) if test_r2 is not None else float("nan"),
                "train_r2": float(train_r2) if train_r2 is not None else float("nan"),
                "val_r2": float(val_r2) if val_r2 is not None else float("nan"),
                "overfit_gap": float(gap),
            }

    if best is None:
        raise RuntimeError("No suitable candidate runs found (check metrics/tags/thresholds).")

    return best, best_info


def find_model_version_for_run(
    client: MlflowClient,
    registered_model_name: str,
    run_id: str,
) -> Optional[str]:
    """
    Returns model version (string) for a given registered model name + run_id.
    """
    versions = client.search_model_versions(f"name = '{registered_model_name}'")
    for v in versions:
        if v.run_id == run_id:
            return v.version
    return None


def set_alias(
    client: MlflowClient,
    registered_model_name: str,
    version: str,
    alias: str,
) -> None:
    client.set_registered_model_alias(
        name=registered_model_name,
        alias=alias,
        version=version,
    )


def stage_to_alias(stage: str) -> str:
    s = str(stage).strip().lower()
    if s == "production":
        return "prod"
    if s == "staging":
        return "staging"
    return s


def family_to_registry_suffix(family: str) -> str:
    f = str(family).strip().lower()
    if f == "histgradientboosting":
        return "hgb"
    return f


def ensure_registered_model(client: MlflowClient, model_name: str) -> None:
    try:
        client.get_registered_model(model_name)
    except Exception:
        client.create_registered_model(model_name)


def clone_version_to_winner_model(
    client: MlflowClient,
    source_model_name: str,
    source_version: str,
    winner_model_name: str,
    run_id: str,
) -> str:
    """
    Create a new model version in a stable winner model name using source model version artifacts.
    """
    mv = client.get_model_version(source_model_name, source_version)
    ensure_registered_model(client, winner_model_name)
    new_mv = client.create_model_version(
        name=winner_model_name,
        source=mv.source,
        run_id=run_id,
    )
    return str(new_mv.version)


def expected_columns_from_loaded_model(model) -> list[str]:
    schema = model.metadata.get_input_schema()
    if schema and schema.inputs:
        cols = [c.name for c in schema.inputs if c.name]
        if cols:
            return cols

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


def validate_serving_contract(model_uri: str) -> tuple[bool, list[str], list[str]]:
    try:
        model = mlflow.pyfunc.load_model(model_uri)
    except Exception:
        return False, [], []
    cols = expected_columns_from_loaded_model(model)
    if not cols:
        return False, [], []
    weather_cols = [c for c in cols if c in OPEN_METEO_FEATURE_COLUMNS]
    return True, cols, weather_cols


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracking-uri", default="http://127.0.0.1:5000")
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--site", default="GSY8B")
    ap.add_argument("--target", default="e_kwh_5m")
    ap.add_argument("--horizons-minutes", default="5,10,60", help="Comma-separated minutes (e.g., 5,10,60)")
    ap.add_argument("--stage-map", default="5=Production,10=Production,60=Staging",
                    help="Mapping horizon_minutes=Stage, comma-separated")
    ap.add_argument("--model-family", default="auto",
                    help="One model family (e.g. xgboost) or 'auto' to select best among --candidate-families")
    ap.add_argument("--candidate-families", default="xgboost,randomforest,hgb,baseline",
                    help="Comma-separated families considered when --model-family=auto")
    ap.add_argument(
        "--required-feature-set",
        default=None,
        help="Only consider runs with this feature_set tag (e.g. compact_plus_inv).",
    )

    # Overfitting penalty knobs
    ap.add_argument("--alpha", type=float, default=1.0, help="Penalty strength for overfit gap (0 disables penalty)")
    ap.add_argument("--beta-r2", type=float, default=0.5, help="Weight for (train_r2 - val_r2) inside gap")
    ap.add_argument("--max-gap", type=float, default=None, help="Hard reject if overfit_gap > max-gap (optional)")
    ap.add_argument("--dry-run", action="store_true", help="Compute/print winners without setting alias")
    ap.add_argument("--update-winner-model", action="store_true",
                    help="Clone selected version into stable winner model name and set alias there")
    ap.add_argument(
        "--validate-serving-contract",
        action="store_true",
        help="Validate model input schema/pipeline before promotion; skip model if contract is not inferable.",
    )

    args = ap.parse_args()

    mlflow.set_tracking_uri(args.tracking_uri)
    client = MlflowClient()

    exp_id = get_experiment_id(client, args.experiment)

    # Parse stage map
    stage_map = {}
    for item in args.stage_map.split(","):
        item = item.strip()
        if not item:
            continue
        h_str, stage = item.split("=")
        stage_map[int(h_str.strip())] = stage.strip()

    horizons = parse_horizons(args.horizons_minutes)

    print(f"Tracking URI: {args.tracking_uri}")
    print(f"Experiment: {args.experiment} (id={exp_id})")
    candidate_families = [x.strip() for x in args.candidate_families.split(",") if x.strip()]
    mode_text = args.model_family if args.model_family != "auto" else f"auto({','.join(candidate_families)})"
    print(f"Model family selection: {mode_text}")
    if args.required_feature_set:
        print(f"Required feature_set: {args.required_feature_set}")
    print(f"Selection: score = val_day_srad_rmse * (1 + alpha * gap), alpha={args.alpha}, beta_r2={args.beta_r2}, max_gap={args.max_gap}")
    print("")

    for hm in horizons:
        stage = stage_map.get(hm, "Staging")
        selected_families = candidate_families if args.model_family == "auto" else [args.model_family]

        runs = search_candidate_runs(
            client,
            exp_id,
            horizon_minutes=hm,
            model_families=selected_families,
            required_feature_set=args.required_feature_set,
        )
        if not runs:
            print(f"[{hm}m] No runs found for horizon_minutes={hm}. Skipping.")
            continue

        best_run, best_info = pick_best_run(
            runs,
            alpha=args.alpha,
            beta_r2=args.beta_r2,
            max_gap=args.max_gap,
        )

        run_id = best_run.info.run_id
        best_family = best_info["model_family"]
        reg_family = family_to_registry_suffix(best_family)
        registered_model_name = f"E3_{args.site}_{args.target}_h{hm:03d}m_{reg_family}"
        version = find_model_version_for_run(client, registered_model_name, run_id)

        if version is None:
            print(f"[{hm}m] Best run_id={run_id} but no matching model version found in Registry for {registered_model_name}.")
            print("       Ensure train.py registers the model with the expected name.")
            continue

        if args.validate_serving_contract:
            model_uri = f"models:/{registered_model_name}/{version}"
            ok_contract, expected_cols, weather_cols = validate_serving_contract(model_uri)
            if not ok_contract:
                print(f"[{hm}m] Contract validation failed for {model_uri}. Skipping promotion.")
                print("       Model has no usable input schema and no detectable sklearn preprocess columns.")
                continue
            print(
                f"[{hm}m] Contract OK | features={len(expected_cols)} | weather_features={weather_cols}"
            )

        alias = stage_to_alias(stage)

        winner_model_name = f"E3_{args.site}_{args.target}_h{hm:03d}m_winner"
        winner_version = None

        if not args.dry_run:
            # Keep alias on family model for traceability.
            set_alias(client, registered_model_name, version, alias)
            if args.update_winner_model:
                winner_version = clone_version_to_winner_model(
                    client=client,
                    source_model_name=registered_model_name,
                    source_version=version,
                    winner_model_name=winner_model_name,
                    run_id=run_id,
                )
                set_alias(client, winner_model_name, winner_version, alias)

        action = "DRY-RUN WINNER" if args.dry_run else f"PROMOTED -> {stage} and @{alias}"
        print(f"[{hm}m] {action} | family={best_family} | {registered_model_name} v{version}")
        if winner_version is not None:
            print(f"       winner_model={winner_model_name} v{winner_version} @{alias}")
        print(f"       run_id={run_id}")
        print(f"       score={best_info['score']:.6f} | val_day_srad_rmse={best_info['val_day_srad_rmse']:.6f} | overfit_gap={best_info['overfit_gap']:.6f}")
        print(f"       train_rmse={best_info['train_rmse']:.6f} | val_rmse={best_info['val_rmse']:.6f} | test_rmse={best_info['test_rmse']:.6f}")
        print(f"       train_r2={best_info['train_r2']:.6f} | val_r2={best_info['val_r2']:.6f} | test_r2={best_info['test_r2']:.6f}")
        print("")

    print("Done.")


if __name__ == "__main__":
    main()
