"""Extract domain-specific features from cleaned LeetCode profile statistics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from config.config import (
    DEFAULT_CATALOG_COUNTS,
    DIFFICULTY_WEIGHTS,
    FEATURE_COLUMNS,
    TOTAL_CORE_TOPICS,
)


def get_feature_columns() -> list[str]:
    """Return the ordered list of model input feature column names."""
    return list(FEATURE_COLUMNS)


def engineer_features(
    df: pd.DataFrame,
    catalog_counts: dict[str, int] | None = None,
) -> pd.DataFrame:
    """Compute engineered features grounded in the LeetCode problem catalog."""
    featured = df.copy()
    counts = catalog_counts or DEFAULT_CATALOG_COUNTS

    easy = featured["easy_solved"].astype(float)
    medium = featured["medium_solved"].astype(float)
    hard = featured["hard_solved"].astype(float)
    total = np.maximum(featured["total_solved"].astype(float), 1.0)
    has_solved = (featured["total_solved"].astype(float) > 0).astype(float)

    # Weighted problem score places higher emphasis on Medium and Hard questions
    featured["weighted_problem_score"] = (
        easy * DIFFICULTY_WEIGHTS["Easy"]
        + medium * DIFFICULTY_WEIGHTS["Medium"]
        + hard * DIFFICULTY_WEIGHTS["Hard"]
    )

    featured["medium_hard_ratio"] = ((medium + hard) / total) * has_solved
    featured["hard_ratio"] = (hard / total) * has_solved

    # Ideal interview-prep ratio: ~30% Easy, ~50% Medium, ~20% Hard
    easy_share = (easy / total) * has_solved
    med_share = (medium / total) * has_solved
    hard_share = (hard / total) * has_solved
    balance_gap = (
        np.abs(easy_share - 0.30)
        + np.abs(med_share - 0.50)
        + np.abs(hard_share - 0.20)
    ) / 2.0
    featured["difficulty_balance_score"] = np.clip(1.0 - balance_gap, 0.0, 1.0) * has_solved

    # Real catalog completion ratios
    featured["easy_completion_ratio"] = np.clip(
        easy / float(max(counts["Easy"], 1)), 0.0, 1.0
    )
    featured["medium_completion_ratio"] = np.clip(
        medium / float(max(counts["Medium"], 1)), 0.0, 1.0
    )
    featured["hard_completion_ratio"] = np.clip(
        hard / float(max(counts["Hard"], 1)), 0.0, 1.0
    )
    featured["catalog_completion_ratio"] = np.clip(
        featured["total_solved"].astype(float) / float(max(counts["Total"], 1)),
        0.0,
        1.0,
    )

    # Consistency index combines recent active days (0..365) and streak (0..90+)
    active_norm = np.clip(featured["active_days_last_year"].astype(float) / 240.0, 0.0, 1.0)
    streak_norm = np.clip(featured["streak_days"].astype(float) / 90.0, 0.0, 1.0)
    featured["consistency_index"] = 0.65 * active_norm + 0.35 * streak_norm

    # Contest performance combines normalized rating (1200..2200) and participation
    rating = featured["contest_rating"].astype(float)
    contests = featured["contests_attended"].astype(float)
    rating_norm = np.where(
        rating > 0,
        np.clip((rating - 1200.0) / 1000.0, 0.0, 1.0),
        0.0,
    )
    participation_norm = np.clip(contests / 20.0, 0.0, 1.0)
    featured["contest_performance_score"] = 0.75 * rating_norm + 0.25 * participation_norm

    featured["topic_coverage_ratio"] = np.clip(
        featured["topics_covered"].astype(float) / float(TOTAL_CORE_TOPICS),
        0.0,
        1.0,
    )
    featured["acceptance_efficiency"] = np.clip(
        featured["acceptance_rate"].astype(float) / 100.0,
        0.0,
        1.0,
    )

    return featured
