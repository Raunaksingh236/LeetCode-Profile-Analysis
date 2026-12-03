"""Main entry point for the LeetCode Profile Analysis ML pipeline and API."""

from __future__ import annotations

import argparse
import json
from typing import Any

from config.config import (
    CATALOG_SUMMARY_REPORT,
    CLEANED_DATA_FILE,
    DEFAULT_CATALOG_COUNTS,
    FEATURES_DATA_FILE,
    PROBLEM_CATALOG_CLEANED_FILE,
    PROBLEM_CATALOG_RAW_FILE,
    RAW_DATA_FILE,
    SYNTHETIC_DATASET_SIZE,
)
from src.data_collection import (
    collect_profiles_for_usernames,
    extract_catalog_statistics,
    generate_synthetic_profiles,
    load_problem_catalog,
)
from src.data_preprocessing import clean_problem_catalog, clean_profile_data
from src.feature_engineering import engineer_features
from src.model_evaluation import evaluate_and_report
from src.model_training import train_and_select_model
from src.prediction import ReadinessPredictor
from src.readiness_scoring import add_readiness_targets


def run_training_pipeline(
    num_samples: int = SYNTHETIC_DATASET_SIZE,
    usernames: list[str] | None = None,
) -> dict[str, Any]:
    """Execute catalog cleaning, profile preparation, feature engineering, CV, training, and evaluation."""
    catalog_counts = dict(DEFAULT_CATALOG_COUNTS)
    raw_catalog_df = None
    if PROBLEM_CATALOG_RAW_FILE.exists():
        raw_catalog_df = load_problem_catalog(PROBLEM_CATALOG_RAW_FILE)
        cleaned_catalog_df = clean_problem_catalog(
            raw_catalog_df,
            output_path=PROBLEM_CATALOG_CLEANED_FILE,
            summary_path=CATALOG_SUMMARY_REPORT,
        )
        catalog_stats = extract_catalog_statistics(cleaned_catalog_df)
        catalog_counts = catalog_stats["counts"]

    if usernames:
        raw_df = collect_profiles_for_usernames(usernames, output_path=RAW_DATA_FILE)
        if raw_df.empty:
            raw_df = generate_synthetic_profiles(
                num_samples=num_samples,
                output_path=RAW_DATA_FILE,
                catalog_df=raw_catalog_df,
            )
    else:
        raw_df = generate_synthetic_profiles(
            num_samples=num_samples,
            output_path=RAW_DATA_FILE,
            catalog_df=raw_catalog_df,
        )

    cleaned_df = clean_profile_data(
        raw_df,
        output_path=CLEANED_DATA_FILE,
        catalog_counts=catalog_counts,
    )
    featured_df = engineer_features(cleaned_df, catalog_counts=catalog_counts)
    scored_df = add_readiness_targets(featured_df, output_path=FEATURES_DATA_FILE)

    training_result = train_and_select_model(scored_df)
    eval_metrics = evaluate_and_report(training_result)

    return {
        "catalog_problems": catalog_counts["Total"],
        "samples": len(scored_df),
        "selected_classifier": training_result["metadata"]["selected_classifier"],
        "classifier_accuracy": eval_metrics["classifier"]["accuracy"],
        "classifier_macro_f1": eval_metrics["classifier"]["macro_f1"],
        "selected_regressor": training_result["metadata"]["selected_regressor"],
        "regressor_rmse": eval_metrics["regressor"]["rmse"],
        "regressor_r2": eval_metrics["regressor"]["r2_score"],
    }


def main() -> None:
    """Parse CLI arguments and run training, prediction, or API server."""
    parser = argparse.ArgumentParser(description="LeetCode Profile Analysis ML CLI")
    parser.add_argument(
        "--mode",
        choices=["train", "predict", "serve"],
        default="train",
        help="Execution mode (default: train)",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=SYNTHETIC_DATASET_SIZE,
        help="Number of synthetic profiles to generate when training",
    )
    parser.add_argument(
        "--username",
        type=str,
        default="",
        help="LeetCode username or profile URL for predict mode",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Host for serve mode",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port for serve mode",
    )
    args = parser.parse_args()

    if args.mode == "train":
        summary = run_training_pipeline(num_samples=args.samples)
        print("Training pipeline completed successfully:")
        print(json.dumps(summary, indent=2))
    elif args.mode == "predict":
        predictor = ReadinessPredictor()
        if args.username:
            result = predictor.predict_username(args.username)
        else:
            sample_profile = {
                "username": "sample_candidate",
                "easy_solved": 110,
                "medium_solved": 145,
                "hard_solved": 28,
                "acceptance_rate": 58.5,
                "contest_rating": 1685.0,
                "contests_attended": 12,
                "ranking": 95000,
                "streak_days": 42,
                "active_days_last_year": 175,
                "topics_covered": 12,
            }
            result = predictor.predict_profile(sample_profile)
        print(json.dumps(result, indent=2))
    elif args.mode == "serve":
        import uvicorn

        uvicorn.run("app.app:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
