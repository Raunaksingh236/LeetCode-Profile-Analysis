"""Calculate deterministic LeetCode readiness scores and assign readiness tiers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config.config import (
    FEATURES_DATA_FILE,
    READINESS_THRESHOLDS,
    SCORE_WEIGHTS,
)


def assign_readiness_level(score: float) -> str:
    """Map a numeric readiness score (0-100) to a readiness tier label."""
    for threshold, label in READINESS_THRESHOLDS:
        if score >= threshold:
            return label
    return READINESS_THRESHOLDS[-1][1]


def compute_score_components(df: pd.DataFrame) -> pd.DataFrame:
    """Compute normalized sub-scores (0-100) and overall readiness score."""
    scored = df.copy()

    # Volume target: 1100 weighted problem points represents full marks
    volume_score = np.clip(scored["weighted_problem_score"] / 1100.0, 0.0, 1.0) * 100.0

    # Difficulty depth rewards both medium/hard share and hard ratio
    depth_raw = 0.60 * scored["medium_hard_ratio"] + 0.40 * np.clip(
        scored["hard_ratio"] / 0.25, 0.0, 1.0
    )
    difficulty_depth_score = np.clip(depth_raw, 0.0, 1.0) * 100.0

    consistency_score = np.clip(scored["consistency_index"], 0.0, 1.0) * 100.0
    contest_score = np.clip(scored["contest_performance_score"], 0.0, 1.0) * 100.0
    acceptance_score = np.clip(scored["acceptance_efficiency"], 0.0, 1.0) * 100.0
    topic_score = np.clip(scored["topic_coverage_ratio"], 0.0, 1.0) * 100.0

    scored["score_problem_volume"] = np.round(volume_score, 2)
    scored["score_difficulty_depth"] = np.round(difficulty_depth_score, 2)
    scored["score_consistency"] = np.round(consistency_score, 2)
    scored["score_contest_performance"] = np.round(contest_score, 2)
    scored["score_acceptance_efficiency"] = np.round(acceptance_score, 2)
    scored["score_topic_coverage"] = np.round(topic_score, 2)

    total_score = (
        SCORE_WEIGHTS["problem_volume"] * volume_score
        + SCORE_WEIGHTS["difficulty_depth"] * difficulty_depth_score
        + SCORE_WEIGHTS["consistency"] * consistency_score
        + SCORE_WEIGHTS["contest_performance"] * contest_score
        + SCORE_WEIGHTS["acceptance_efficiency"] * acceptance_score
        + SCORE_WEIGHTS["topic_coverage"] * topic_score
    )
    scored["readiness_score"] = np.round(np.clip(total_score, 0.0, 100.0), 2)
    scored["readiness_level"] = scored["readiness_score"].apply(assign_readiness_level)
    return scored


def calculate_readiness_score(profile: dict[str, Any] | pd.DataFrame) -> dict[str, Any] | pd.DataFrame:
    """Calculate readiness score for either a single featured row/dict or a DataFrame."""
    if isinstance(profile, pd.DataFrame):
        return compute_score_components(profile)

    row_df = pd.DataFrame([profile])
    scored = compute_score_components(row_df).iloc[0]
    return {
        "readiness_score": float(scored["readiness_score"]),
        "readiness_level": str(scored["readiness_level"]),
        "breakdown": {
            "problem_volume": float(scored["score_problem_volume"]),
            "difficulty_depth": float(scored["score_difficulty_depth"]),
            "consistency": float(scored["score_consistency"]),
            "contest_performance": float(scored["score_contest_performance"]),
            "acceptance_efficiency": float(scored["score_acceptance_efficiency"]),
            "topic_coverage": float(scored["score_topic_coverage"]),
        },
    }


def add_readiness_targets(
    df: pd.DataFrame,
    output_path: Path | None = FEATURES_DATA_FILE,
) -> pd.DataFrame:
    """Attach readiness scores and target labels and optionally persist to CSV."""
    result = compute_score_components(df)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(output_path, index=False)
    return result
