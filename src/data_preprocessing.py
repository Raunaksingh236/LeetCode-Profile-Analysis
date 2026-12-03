"""Clean and prepare LeetCode problem catalog and candidate profile datasets."""

from __future__ import annotations

import ast
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config.config import (
    CATALOG_SUMMARY_REPORT,
    CLEANED_DATA_FILE,
    DEFAULT_CATALOG_COUNTS,
    DIFFICULTY_WEIGHTS,
    PROBLEM_CATALOG_CLEANED_FILE,
    RAW_DATA_FILE,
    RAW_NUMERIC_COLUMNS,
    TOTAL_CORE_TOPICS,
)


def load_raw_data(path: Path = RAW_DATA_FILE) -> pd.DataFrame:
    """Load raw profile dataset from CSV."""
    if not path.exists():
        raise FileNotFoundError(f"Raw dataset not found at: {path}")
    return pd.read_csv(path)


def _parse_topic_tags(raw_value: Any) -> list[str]:
    if pd.isna(raw_value):
        return []
    text = str(raw_value).strip()
    if not text:
        return []
    if text.startswith("["):
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, list):
                return [str(item).strip() for item in parsed if str(item).strip()]
        except (ValueError, SyntaxError):
            pass
    return [part.strip() for part in text.split("|") if part.strip()]


def clean_problem_catalog(
    df: pd.DataFrame,
    output_path: Path | None = PROBLEM_CATALOG_CLEANED_FILE,
    summary_path: Path | None = CATALOG_SUMMARY_REPORT,
) -> pd.DataFrame:
    """Clean and normalize the LeetCode problem catalog dataset."""
    if df.empty:
        raise ValueError("Problem catalog DataFrame is empty.")

    keep_cols = [
        "question_id",
        "title",
        "title_slug",
        "difficulty",
        "category",
        "acceptance_rate",
        "total_accepted_raw",
        "total_submissions_raw",
        "topic_tags",
        "is_favorite",
        "paid_only",
        "has_solution",
        "has_video_solution",
        "has_detailed_content",
        "has_code_definition",
    ]
    existing_cols = [col for col in keep_cols if col in df.columns]
    cleaned = df[existing_cols].copy()

    cleaned["question_id"] = pd.to_numeric(cleaned["question_id"], errors="coerce")
    cleaned = cleaned.dropna(subset=["question_id", "title_slug"])
    cleaned["question_id"] = cleaned["question_id"].astype(int)
    cleaned = cleaned.drop_duplicates(subset=["question_id"], keep="first")
    cleaned = cleaned.drop_duplicates(subset=["title_slug"], keep="first")

    cleaned["title"] = cleaned["title"].astype(str).str.strip()
    cleaned["title_slug"] = cleaned["title_slug"].astype(str).str.strip()
    cleaned["difficulty"] = (
        cleaned["difficulty"].astype(str).str.strip().str.title()
    )
    cleaned["difficulty"] = cleaned["difficulty"].where(
        cleaned["difficulty"].isin(["Easy", "Medium", "Hard"]),
        "Medium",
    )
    if "category" in cleaned.columns:
        cleaned["category"] = cleaned["category"].fillna("Algorithms").astype(str).str.strip()
    else:
        cleaned["category"] = "Algorithms"

    cleaned["acceptance_rate"] = (
        pd.to_numeric(cleaned["acceptance_rate"], errors="coerce")
        .fillna(50.0)
        .clip(lower=0.0, upper=100.0)
        .round(2)
    )
    for raw_col in ("total_accepted_raw", "total_submissions_raw"):
        if raw_col in cleaned.columns:
            cleaned[raw_col] = (
                pd.to_numeric(cleaned[raw_col], errors="coerce")
                .fillna(0)
                .clip(lower=0)
                .astype(int)
            )
        else:
            cleaned[raw_col] = 0

    for bool_col in (
        "is_favorite",
        "paid_only",
        "has_solution",
        "has_video_solution",
        "has_detailed_content",
        "has_code_definition",
    ):
        if bool_col in cleaned.columns:
            cleaned[bool_col] = cleaned[bool_col].fillna(False).astype(bool)
        else:
            cleaned[bool_col] = False

    parsed_tags = cleaned["topic_tags"].apply(_parse_topic_tags) if "topic_tags" in cleaned.columns else pd.Series([[] for _ in range(len(cleaned))])
    cleaned["topic_tags"] = parsed_tags.apply(lambda tags: "|".join(tags))
    cleaned["topic_count"] = parsed_tags.apply(len).astype(int)
    cleaned["difficulty_weight"] = cleaned["difficulty"].map(DIFFICULTY_WEIGHTS).astype(float)

    cleaned = cleaned.sort_values("question_id").reset_index(drop=True)

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cleaned.to_csv(output_path, index=False)

    if summary_path is not None:
        tag_counter: Counter[str] = Counter()
        for tags in parsed_tags:
            tag_counter.update(tags)
        summary = {
            "total_problems": int(len(cleaned)),
            "difficulty_distribution": {
                str(k): int(v) for k, v in cleaned["difficulty"].value_counts().items()
            },
            "category_distribution": {
                str(k): int(v) for k, v in cleaned["category"].value_counts().items()
            },
            "mean_acceptance_by_difficulty": {
                str(k): round(float(v), 2)
                for k, v in cleaned.groupby("difficulty")["acceptance_rate"].mean().items()
            },
            "free_problems": int((~cleaned["paid_only"]).sum()),
            "paid_only_problems": int(cleaned["paid_only"].sum()),
            "unique_topic_tags": len(tag_counter),
            "top_20_topics": [
                {"topic": topic, "count": count}
                for topic, count in tag_counter.most_common(20)
            ],
        }
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    return cleaned


def clean_profile_data(
    df: pd.DataFrame,
    output_path: Path | None = CLEANED_DATA_FILE,
    catalog_counts: dict[str, int] | None = None,
) -> pd.DataFrame:
    """Clean, validate, and normalize raw LeetCode profile records."""
    if df.empty:
        raise ValueError("Input DataFrame is empty; cannot clean profile data.")

    bounds = catalog_counts or DEFAULT_CATALOG_COUNTS
    cleaned = df.copy()

    if "username" in cleaned.columns:
        cleaned["username"] = (
            cleaned["username"].astype(str).str.strip().replace("", np.nan)
        )
        cleaned = cleaned.dropna(subset=["username"])
        cleaned = cleaned.drop_duplicates(subset=["username"], keep="first")

    for col in RAW_NUMERIC_COLUMNS:
        if col not in cleaned.columns:
            cleaned[col] = 0.0
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    if cleaned["acceptance_rate"].notna().any():
        median_acc = float(cleaned["acceptance_rate"].median())
    else:
        median_acc = 50.0
    cleaned["acceptance_rate"] = cleaned["acceptance_rate"].fillna(median_acc)

    for col in RAW_NUMERIC_COLUMNS:
        if col != "acceptance_rate":
            cleaned[col] = cleaned[col].fillna(0.0)

    cleaned["easy_solved"] = (
        cleaned["easy_solved"].clip(lower=0, upper=bounds["Easy"]).round().astype(int)
    )
    cleaned["medium_solved"] = (
        cleaned["medium_solved"].clip(lower=0, upper=bounds["Medium"]).round().astype(int)
    )
    cleaned["hard_solved"] = (
        cleaned["hard_solved"].clip(lower=0, upper=bounds["Hard"]).round().astype(int)
    )

    for count_col in ("contests_attended", "ranking", "streak_days"):
        cleaned[count_col] = cleaned[count_col].clip(lower=0).round().astype(int)

    cleaned["active_days_last_year"] = (
        cleaned["active_days_last_year"].clip(lower=0, upper=365).round().astype(int)
    )
    cleaned["topics_covered"] = (
        cleaned["topics_covered"]
        .clip(lower=0, upper=TOTAL_CORE_TOPICS)
        .round()
        .astype(int)
    )
    cleaned["acceptance_rate"] = cleaned["acceptance_rate"].clip(lower=0.0, upper=100.0)
    cleaned["contest_rating"] = cleaned["contest_rating"].clip(lower=0.0, upper=4000.0)

    cleaned["total_solved"] = (
        cleaned["easy_solved"] + cleaned["medium_solved"] + cleaned["hard_solved"]
    )

    cleaned = cleaned.reset_index(drop=True)

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cleaned.to_csv(output_path, index=False)

    return cleaned
