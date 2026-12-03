"""Central configuration for the LeetCode Profile Analysis module."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = ROOT_DIR / "dataset"
RAW_DATA_DIR = DATASET_DIR / "raw"
PROCESSED_DATA_DIR = DATASET_DIR / "processed"
MODELS_DIR = ROOT_DIR / "models"
OUTPUTS_DIR = ROOT_DIR / "outputs"
PLOTS_DIR = OUTPUTS_DIR / "plots"
REPORTS_DIR = OUTPUTS_DIR / "reports"

# Raw and processed dataset paths
PROBLEM_CATALOG_RAW_FILE = RAW_DATA_DIR / "leetcode_combined_dataset.csv"
PROBLEM_CATALOG_CLEANED_FILE = PROCESSED_DATA_DIR / "leetcode_problems_cleaned.csv"
RAW_DATA_FILE = RAW_DATA_DIR / "leetcode_profiles_raw.csv"
CLEANED_DATA_FILE = PROCESSED_DATA_DIR / "leetcode_profiles_cleaned.csv"
FEATURES_DATA_FILE = PROCESSED_DATA_DIR / "leetcode_features.csv"

# Model and report output paths
MODEL_FILE = MODELS_DIR / "readiness_classifier.pkl"
REGRESSOR_MODEL_FILE = MODELS_DIR / "readiness_regressor.pkl"
MODEL_METADATA_FILE = MODELS_DIR / "model_metadata.json"
CATALOG_SUMMARY_REPORT = REPORTS_DIR / "catalog_summary.json"
EVAL_REPORT_JSON = REPORTS_DIR / "evaluation_report.json"
EVAL_REPORT_MD = REPORTS_DIR / "evaluation_report.md"
CONFUSION_MATRIX_PLOT = PLOTS_DIR / "confusion_matrix.png"
FEATURE_IMPORTANCE_PLOT = PLOTS_DIR / "feature_importance.png"
REGRESSION_SCATTER_PLOT = PLOTS_DIR / "regression_actual_vs_pred.png"

LEETCODE_GRAPHQL_URL = "https://leetcode.com/graphql"
REQUEST_TIMEOUT_SECONDS = 15

RANDOM_SEED = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
SYNTHETIC_DATASET_SIZE = 600

# Baseline catalog totals grounded in leetcode_combined_dataset.csv (3,511 problems)
DEFAULT_CATALOG_COUNTS = {
    "Easy": 871,
    "Medium": 1821,
    "Hard": 819,
    "Total": 3511,
}

DIFFICULTY_WEIGHTS = {
    "Easy": 1.0,
    "Medium": 2.5,
    "Hard": 5.0,
}

CORE_INTERVIEW_TOPICS = (
    "Array",
    "String",
    "Hash Table",
    "Dynamic Programming",
    "Math",
    "Sorting",
    "Greedy",
    "Depth-First Search",
    "Binary Search",
    "Matrix",
    "Tree",
    "Breadth-First Search",
    "Two Pointers",
    "Heap (Priority Queue)",
    "Stack",
)
TOTAL_CORE_TOPICS = len(CORE_INTERVIEW_TOPICS)

READINESS_LEVELS = (
    "Needs Improvement",
    "Developing",
    "Interview Ready",
    "Placement Ready",
)

READINESS_THRESHOLDS = (
    (75.0, "Placement Ready"),
    (55.0, "Interview Ready"),
    (35.0, "Developing"),
    (0.0, "Needs Improvement"),
)

# Weights used in the deterministic readiness score calculation (sum = 1.0)
SCORE_WEIGHTS = {
    "problem_volume": 0.30,
    "difficulty_depth": 0.25,
    "consistency": 0.15,
    "contest_performance": 0.15,
    "acceptance_efficiency": 0.08,
    "topic_coverage": 0.07,
}

RAW_NUMERIC_COLUMNS = (
    "easy_solved",
    "medium_solved",
    "hard_solved",
    "total_solved",
    "acceptance_rate",
    "contest_rating",
    "contests_attended",
    "ranking",
    "streak_days",
    "active_days_last_year",
    "topics_covered",
)

FEATURE_COLUMNS = (
    "easy_solved",
    "medium_solved",
    "hard_solved",
    "total_solved",
    "acceptance_rate",
    "contest_rating",
    "contests_attended",
    "streak_days",
    "active_days_last_year",
    "topics_covered",
    "weighted_problem_score",
    "medium_hard_ratio",
    "hard_ratio",
    "difficulty_balance_score",
    "catalog_completion_ratio",
    "easy_completion_ratio",
    "medium_completion_ratio",
    "hard_completion_ratio",
    "consistency_index",
    "contest_performance_score",
    "topic_coverage_ratio",
    "acceptance_efficiency",
)
