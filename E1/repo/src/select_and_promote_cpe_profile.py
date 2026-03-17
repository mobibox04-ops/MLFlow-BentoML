import argparse
from typing import Dict, List, Optional, Tuple

import mlflow
from mlflow.tracking import MlflowClient


PROBLEM_TYPE = "normal_vs_active"
TASK_NAME = "cpe_profile_detection"


def safe_float(x, default=None):
    try:
        if x is None:
            return default
        return float(x)
    except Exception:
        return default


def parse_text_list(value: str) -> List[str]:
    return [item.strip() for item in str(value).split(",") if item.strip()]


def get_experiment_id(client: MlflowClient, experiment_name: str) -> str:
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise RuntimeError(f"Experiment not found: {experiment_name}")
    return experiment.experiment_id


def ensure_registered_model(client: MlflowClient, model_name: str) -> None:
    try:
        client.get_registered_model(model_name)
    except Exception:
        client.create_registered_model(model_name)


def stage_to_alias(stage: str) -> str:
    stage_norm = str(stage).strip().lower()
    if stage_norm == "production":
        return "prod"
    if stage_norm == "staging":
        return "staging"
    return stage_norm


def set_alias(client: MlflowClient, registered_model_name: str, version: str, alias: str) -> None:
    client.set_registered_model_alias(name=registered_model_name, alias=alias, version=version)


def family_to_registry_suffix(family: str) -> str:
    family_norm = str(family).strip().lower()
    if family_norm == "histgradientboosting":
        return "hgb"
    return family_norm


def search_candidate_runs(
    client: MlflowClient,
    experiment_id: str,
    window_seconds: int,
    model_families: Optional[List[str]] = None,
) -> List[mlflow.entities.Run]:
    runs = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string="",
        order_by=["attributes.start_time DESC"],
        max_results=5000,
    )

    allowed = set(item.strip().lower() for item in (model_families or []))
    selected: List[mlflow.entities.Run] = []
    for run in runs:
        if str(run.info.status).upper() != "FINISHED":
            continue
        if str(run.data.tags.get("task", "")).strip().lower() != TASK_NAME:
            continue

        run_problem = str(run.data.tags.get("problem_type", run.data.params.get("problem_type", PROBLEM_TYPE))).strip().lower()
        if run_problem != PROBLEM_TYPE:
            continue

        run_window = safe_float(run.data.tags.get("window_seconds", run.data.params.get("window_seconds")))
        if run_window is None or int(run_window) != int(window_seconds):
            continue

        family = family_to_registry_suffix(str(run.data.tags.get("model_family", "")))
        if allowed and family not in allowed:
            continue

        if safe_float(run.data.metrics.get("test_macro_f1")) is None:
            continue
        selected.append(run)
    return selected


def transition_guardrail_ok(metrics: Dict[str, float], min_transition_score: Optional[float]) -> bool:
    if min_transition_score is None:
        return True

    first = safe_float(metrics.get("transition_first20_normal_frac"))
    last = safe_float(metrics.get("transition_last20_active_frac"))
    if first is None or last is None:
        return False
    return min(first, last) >= float(min_transition_score)


def pick_best_run(
    runs: List[mlflow.entities.Run],
    min_test_balanced_accuracy: Optional[float],
    min_transition_score: Optional[float],
) -> Tuple[mlflow.entities.Run, Dict[str, float]]:
    best_run = None
    best_key = None
    best_info: Dict[str, float] = {}

    for run in runs:
        metrics = run.data.metrics
        test_macro_f1 = safe_float(metrics.get("test_macro_f1"))
        test_balanced_accuracy = safe_float(metrics.get("test_balanced_accuracy"))
        test_accuracy = safe_float(metrics.get("test_accuracy"))
        val_macro_f1 = safe_float(metrics.get("val_macro_f1"))
        train_macro_f1 = safe_float(metrics.get("train_macro_f1"))

        if test_macro_f1 is None or test_balanced_accuracy is None or test_accuracy is None:
            continue
        if min_test_balanced_accuracy is not None and test_balanced_accuracy < float(min_test_balanced_accuracy):
            continue
        if not transition_guardrail_ok(metrics, min_transition_score=min_transition_score):
            continue

        generalization_gap = max(0.0, float(train_macro_f1 or test_macro_f1) - float(test_macro_f1))
        ranking_key = (
            float(test_macro_f1),
            float(test_balanced_accuracy),
            float(val_macro_f1 or test_macro_f1),
            -generalization_gap,
            float(test_accuracy),
        )
        if best_key is None or ranking_key > best_key:
            best_run = run
            best_key = ranking_key
            best_info = {
                "test_macro_f1": float(test_macro_f1),
                "test_balanced_accuracy": float(test_balanced_accuracy),
                "test_accuracy": float(test_accuracy),
                "val_macro_f1": float(val_macro_f1 or test_macro_f1),
                "train_macro_f1": float(train_macro_f1 or float("nan")),
                "generalization_gap": float(generalization_gap),
                "transition_first20_normal_frac": float(safe_float(metrics.get("transition_first20_normal_frac"), default=float("nan"))),
                "transition_mid20_active_frac": float(safe_float(metrics.get("transition_mid20_active_frac"), default=float("nan"))),
                "transition_last20_active_frac": float(safe_float(metrics.get("transition_last20_active_frac"), default=float("nan"))),
            }

    if best_run is None:
        raise RuntimeError("No suitable CPE candidate runs found. Check metrics, tags, or guardrails.")
    return best_run, best_info


def register_run_model(client: MlflowClient, run_id: str, registered_model_name: str) -> str:
    ensure_registered_model(client, registered_model_name)
    source = f"runs:/{run_id}/model"
    model_version = client.create_model_version(name=registered_model_name, source=source, run_id=run_id)
    return str(model_version.version)


def clone_model_version(
    client: MlflowClient,
    source_model_name: str,
    source_version: str,
    winner_model_name: str,
    run_id: str,
) -> str:
    model_version = client.get_model_version(source_model_name, source_version)
    ensure_registered_model(client, winner_model_name)
    cloned = client.create_model_version(name=winner_model_name, source=model_version.source, run_id=run_id)
    return str(cloned.version)


def find_logged_model_id_for_run(client: MlflowClient, experiment_id: str, run_id: str) -> Optional[str]:
    logged_models = client.search_logged_models(experiment_ids=[experiment_id], max_results=500)
    for logged_model in logged_models:
        if getattr(logged_model, "source_run_id", None) == run_id and getattr(logged_model, "model_id", None):
            return str(logged_model.model_id)
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tracking-uri", default="http://127.0.0.1:5000")
    parser.add_argument("--experiment", default="E1_CPE_Profile_Detection")
    parser.add_argument("--site", default="ORANGE")
    parser.add_argument("--window-seconds", type=int, default=60)
    parser.add_argument("--stage", default="Production")
    parser.add_argument("--model-family", default="auto", help="One family or 'auto' to select best among --candidate-families")
    parser.add_argument("--candidate-families", default="baseline,logreg,randomforest,hgb")
    parser.add_argument("--min-test-balanced-accuracy", type=float, default=0.90)
    parser.add_argument("--min-transition-score", type=float, default=0.95)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--update-winner-model", action="store_true")
    args = parser.parse_args()

    mlflow.set_tracking_uri(args.tracking_uri)
    client = MlflowClient()
    experiment_id = get_experiment_id(client, args.experiment)

    candidate_families = [item.strip().lower() for item in parse_text_list(args.candidate_families)]
    selected_families = candidate_families if args.model_family == "auto" else [args.model_family.strip().lower()]

    print(f"Tracking URI: {args.tracking_uri}")
    print(f"Experiment: {args.experiment} (id={experiment_id})")
    print(f"Problem type: {PROBLEM_TYPE}")
    print(f"Window seconds: {args.window_seconds}")
    print(f"Model family selection: {args.model_family if args.model_family != 'auto' else f'auto({','.join(candidate_families)})'}")
    print(
        f"Guardrails: min_test_balanced_accuracy={args.min_test_balanced_accuracy}, "
        f"min_transition_score={args.min_transition_score}"
    )
    print("")

    runs = search_candidate_runs(
        client=client,
        experiment_id=experiment_id,
        window_seconds=args.window_seconds,
        model_families=selected_families,
    )
    if not runs:
        raise RuntimeError("No matching CPE runs found.")

    best_run, best_info = pick_best_run(
        runs=runs,
        min_test_balanced_accuracy=args.min_test_balanced_accuracy,
        min_transition_score=args.min_transition_score,
    )

    run_id = best_run.info.run_id
    best_family = family_to_registry_suffix(str(best_run.data.tags.get("model_family", "unknown")))
    alias = stage_to_alias(args.stage)
    family_model_name = f"E1_{args.site}_cpe_{PROBLEM_TYPE}_w{int(args.window_seconds):03d}s_{best_family}"
    winner_model_name = f"E1_{args.site}_cpe_{PROBLEM_TYPE}_w{int(args.window_seconds):03d}s_winner"
    winner_logged_model_id = find_logged_model_id_for_run(client=client, experiment_id=experiment_id, run_id=run_id)

    family_version = None
    winner_version = None
    if not args.dry_run:
        family_version = register_run_model(client, run_id=run_id, registered_model_name=family_model_name)
        set_alias(client, family_model_name, family_version, alias)
        if args.update_winner_model:
            winner_version = clone_model_version(
                client=client,
                source_model_name=family_model_name,
                source_version=family_version,
                winner_model_name=winner_model_name,
                run_id=run_id,
            )
            set_alias(client, winner_model_name, winner_version, alias)

    action = "DRY-RUN WINNER" if args.dry_run else f"PROMOTED -> {args.stage} and @{alias}"
    print(f"[{PROBLEM_TYPE} | {args.window_seconds}s] {action} | family={best_family}")
    print(f"       run_id={run_id}")
    if winner_logged_model_id is not None:
        print(f"       logged_model_id={winner_logged_model_id}")
    if family_version is not None:
        print(f"       family_model={family_model_name} v{family_version} @{alias}")
    if winner_version is not None:
        print(f"       winner_model={winner_model_name} v{winner_version} @{alias}")
    print(
        f"       test_macro_f1={best_info['test_macro_f1']:.6f} "
        f"| test_balanced_accuracy={best_info['test_balanced_accuracy']:.6f} "
        f"| test_accuracy={best_info['test_accuracy']:.6f}"
    )
    print(
        f"       train_macro_f1={best_info['train_macro_f1']:.6f} "
        f"| val_macro_f1={best_info['val_macro_f1']:.6f} "
        f"| generalization_gap={best_info['generalization_gap']:.6f}"
    )
    print(
        f"       transition_first20_normal_frac={best_info['transition_first20_normal_frac']:.6f} "
        f"| transition_mid20_active_frac={best_info['transition_mid20_active_frac']:.6f} "
        f"| transition_last20_active_frac={best_info['transition_last20_active_frac']:.6f}"
    )
    print("")
    if winner_logged_model_id is not None:
        print(f"RESULT_LOGGED_MODEL_ID={winner_logged_model_id}")
    print(f"RESULT_RUN_ID={run_id}")
    print(f"RESULT_PROBLEM_TYPE={PROBLEM_TYPE}")
    print(f"RESULT_WINDOW_SECONDS={int(args.window_seconds)}")
    print("Done.")


if __name__ == "__main__":
    main()
