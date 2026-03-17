import argparse
from typing import List

import mlflow
from mlflow.tracking import MlflowClient


def parse_csv(s: str) -> List[str]:
    return [x.strip() for x in s.split(",") if x.strip()]


def parse_horizons(s: str) -> List[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def family_to_registry_suffix(family: str) -> str:
    f = str(family).strip().lower()
    if f == "histgradientboosting":
        return "hgb"
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracking-uri", default="http://127.0.0.1:5000")
    ap.add_argument("--site", default="GSY8B")
    ap.add_argument("--target", default="e_kwh_5m")
    ap.add_argument("--horizons-minutes", default="5,10,60")
    ap.add_argument("--candidate-families", default="baseline,xgboost,randomforest,hgb")
    ap.add_argument("--required-feature-set", required=True)
    ap.add_argument("--include-winner-models", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    mlflow.set_tracking_uri(args.tracking_uri)
    client = MlflowClient()

    families = [family_to_registry_suffix(x) for x in parse_csv(args.candidate_families)]
    horizons = parse_horizons(args.horizons_minutes)
    required_feature_set = str(args.required_feature_set).strip().lower()

    model_names = []
    for hm in horizons:
        for family in families:
            model_names.append(f"E3_{args.site}_{args.target}_h{hm:03d}m_{family}")
        if args.include_winner_models:
            model_names.append(f"E3_{args.site}_{args.target}_h{hm:03d}m_winner")

    to_delete = []
    for model_name in model_names:
        try:
            versions = client.search_model_versions(f"name = '{model_name}'")
        except Exception:
            continue
        for mv in versions:
            run_id = getattr(mv, "run_id", None)
            if not run_id:
                continue
            try:
                run = client.get_run(run_id)
            except Exception:
                continue
            run_feature_set = str(run.data.tags.get("feature_set", "")).strip().lower()
            if run_feature_set != required_feature_set:
                aliases = list(getattr(mv, "aliases", []) or [])
                to_delete.append(
                    {
                        "model_name": model_name,
                        "version": str(mv.version),
                        "run_id": run_id,
                        "current_stage": getattr(mv, "current_stage", ""),
                        "aliases": aliases,
                        "feature_set": run_feature_set or "<missing>",
                    }
                )

    if not to_delete:
        print("No registry versions matched the cleanup criteria.")
        return

    print(f"Found {len(to_delete)} registry versions with feature_set != {required_feature_set}:")
    for item in to_delete:
        print(
            f"- {item['model_name']} v{item['version']} "
            f"(run_id={item['run_id']}, aliases={item['aliases']}, feature_set={item['feature_set']})"
        )

    if args.dry_run:
        print("Dry-run only. Nothing deleted.")
        return

    for item in to_delete:
        client.delete_model_version(name=item["model_name"], version=item["version"])
        print(f"Deleted {item['model_name']} v{item['version']}")


if __name__ == "__main__":
    main()
