"""Generate ML classification, regression, and problem recommendations for LeetCode profiles."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import pandas as pd

from config.config import (
    CORE_INTERVIEW_TOPICS,
    MODEL_FILE,
    PROBLEM_CATALOG_CLEANED_FILE,
    RAW_NUMERIC_COLUMNS,
    REGRESSOR_MODEL_FILE,
)
from src.data_collection import fetch_leetcode_profile
from src.data_preprocessing import clean_profile_data
from src.feature_engineering import engineer_features
from src.readiness_scoring import calculate_readiness_score


def _build_recommendations(
    row: pd.Series,
    breakdown: dict[str, float],
    weak_topics: list[str] | None = None,
) -> list[str]:
    """Generate targeted preparation recommendations based on weak score dimensions and topics."""
    tips: list[str] = []
    if breakdown["problem_volume"] < 55:
        tips.append("Increase total solved problems toward 250+ with consistent daily practice.")
    if breakdown["difficulty_depth"] < 55 or float(row["medium_solved"]) < 80:
        tips.append("Shift practice mix toward Medium (50%+) and Hard (15%+) interview problems.")
    if breakdown["consistency"] < 50:
        tips.append("Build a 30+ day practice streak and aim for 150+ active days per year.")
    if breakdown["contest_performance"] < 45:
        tips.append("Participate in weekly LeetCode contests to improve timed problem-solving.")
    if weak_topics:
        tips.append(f"Strengthen core interview topics with lowest coverage: {', '.join(weak_topics)}.")
    elif breakdown["topic_coverage"] < 65:
        tips.append("Broaden DSA topic coverage across DP, Graphs, Trees, Sliding Window, and Tries.")
    if not tips:
        tips.append("Maintain weekly contest participation and target company-tagged Hard problems.")
    return tips


def _detect_weak_topics(topic_breakdown: list[dict[str, Any]], limit: int = 4) -> list[str]:
    """Identify core interview topics with the fewest solved problems for this user."""
    if not topic_breakdown:
        return []
    solved_map = {
        str(item["topic"]).lower(): int(item["problems_solved"])
        for item in topic_breakdown
    }
    scored = [
        (topic, solved_map.get(topic.lower(), 0))
        for topic in CORE_INTERVIEW_TOPICS
    ]
    scored.sort(key=lambda pair: pair[1])
    return [topic for topic, _ in scored[:limit]]


def recommend_problems_from_catalog(
    catalog_df: pd.DataFrame | None,
    readiness_level: str,
    focus_topics: list[str] | None = None,
    exclude_slugs: set[str] | None = None,
    limit: int = 6,
) -> list[dict[str, Any]]:
    """Select real free Algorithms problems from the cleaned catalog for next practice."""
    if catalog_df is None or catalog_df.empty:
        return []

    difficulty_plan = {
        "Needs Improvement": ["Easy", "Medium"],
        "Developing": ["Medium", "Easy"],
        "Interview Ready": ["Medium", "Hard"],
        "Placement Ready": ["Hard", "Medium"],
    }
    target_diffs = difficulty_plan.get(readiness_level, ["Medium"])

    pool = catalog_df.copy()
    if exclude_slugs and "title_slug" in pool.columns:
        pool = pool[~pool["title_slug"].isin(exclude_slugs)]
    if "paid_only" in pool.columns:
        pool = pool[~pool["paid_only"]]
    if "category" in pool.columns:
        algo_pool = pool[pool["category"] == "Algorithms"]
        if not algo_pool.empty:
            pool = algo_pool

    topics = [t.strip() for t in (focus_topics or []) if t.strip()]
    if not topics:
        topics = list(CORE_INTERVIEW_TOPICS[:5])

    if "topic_tags" in pool.columns and topics:
        topic_matches = pool[
            pool["topic_tags"].fillna("").apply(
                lambda raw: any(t.lower() in raw.lower().split("|") for t in topics)
            )
        ]
        if not topic_matches.empty:
            pool = topic_matches

    primary_pool = pool[pool["difficulty"] == target_diffs[0]]
    if len(primary_pool) < limit and len(target_diffs) > 1:
        secondary_pool = pool[pool["difficulty"] == target_diffs[1]]
        pool = pd.concat([primary_pool, secondary_pool], ignore_index=True)
    elif not primary_pool.empty:
        pool = primary_pool

    if "has_solution" in pool.columns and "total_accepted_raw" in pool.columns:
        pool = pool.sort_values(
            by=["has_solution", "total_accepted_raw"],
            ascending=[False, False],
        )

    results: list[dict[str, Any]] = []
    for _, item in pool.head(limit).iterrows():
        raw_tags = str(item.get("topic_tags", "") or "")
        tags = [t for t in raw_tags.split("|") if t]
        results.append(
            {
                "question_id": int(item["question_id"]),
                "title": str(item["title"]),
                "title_slug": str(item["title_slug"]),
                "difficulty": str(item["difficulty"]),
                "acceptance_rate": float(item["acceptance_rate"]),
                "topic_tags": tags,
                "url": f"https://leetcode.com/problems/{item['title_slug']}/",
            }
        )
    return results


class ReadinessPredictor:
    """Loads trained readiness classifier and regressor artifacts for inference."""

    def __init__(
        self,
        classifier_path: Path = MODEL_FILE,
        regressor_path: Path | None = REGRESSOR_MODEL_FILE,
        catalog_path: Path = PROBLEM_CATALOG_CLEANED_FILE,
    ) -> None:
        self.classifier_path = Path(classifier_path)
        if not self.classifier_path.exists():
            raise FileNotFoundError(
                f"Trained classifier not found at {self.classifier_path}. Run training first."
            )
        with open(self.classifier_path, "rb") as f:
            cls_artifact = pickle.load(f)

        self.classifier_name: str = cls_artifact["model_name"]
        self.classifier: Any = cls_artifact["model"]
        self.feature_columns: list[str] = cls_artifact["feature_columns"]
        self.classes: list[str] = cls_artifact["classes"]

        self.regressor_name: str | None = None
        self.regressor: Any = None
        if regressor_path is not None and Path(regressor_path).exists():
            with open(regressor_path, "rb") as f:
                reg_artifact = pickle.load(f)
            self.regressor_name = reg_artifact["model_name"]
            self.regressor = reg_artifact["model"]

        self.catalog_df: pd.DataFrame | None = (
            pd.read_csv(catalog_path) if Path(catalog_path).exists() else None
        )
        self._catalog_lookup: dict[str, dict[str, Any]] = {}
        if self.catalog_df is not None and not self.catalog_df.empty:
            for _, row in self.catalog_df.iterrows():
                slug = str(row["title_slug"])
                self._catalog_lookup[slug] = {
                    "question_id": int(row["question_id"]),
                    "difficulty": str(row["difficulty"]),
                    "acceptance_rate": float(row["acceptance_rate"]),
                    "topic_tags": [t for t in str(row.get("topic_tags", "") or "").split("|") if t],
                }

    def _enrich_submissions(self, submissions: list[dict[str, Any]]) -> list[dict[str, Any]]:
        enriched: list[dict[str, Any]] = []
        for sub in submissions:
            slug = str(sub.get("title_slug") or "")
            cat = self._catalog_lookup.get(slug, {})
            enriched.append(
                {
                    **sub,
                    "question_id": cat.get("question_id"),
                    "difficulty": cat.get("difficulty", "Unknown"),
                    "acceptance_rate": cat.get("acceptance_rate"),
                    "topic_tags": cat.get("topic_tags", []),
                }
            )
        return enriched

    def predict_profile(
        self,
        profile: dict[str, Any],
        focus_topics: list[str] | None = None,
    ) -> dict[str, Any]:
        """Run preprocessing, feature engineering, scoring, and dual ML predictions."""
        scalar_payload: dict[str, Any] = {"username": profile.get("username", "candidate")}
        for col in RAW_NUMERIC_COLUMNS:
            if col in profile:
                scalar_payload[col] = profile[col]

        raw_df = pd.DataFrame([scalar_payload])
        cleaned_df = clean_profile_data(raw_df, output_path=None)
        featured_df = engineer_features(cleaned_df)
        row = featured_df.iloc[0]

        score_info = calculate_readiness_score(row.to_dict())
        X = featured_df[self.feature_columns].to_numpy(dtype=float)

        probs = self.classifier.predict_proba(X)[0]
        predicted_level = str(self.classifier.predict(X)[0])
        prob_map = {
            cls: round(float(prob), 4)
            for cls, prob in zip(self.classes, probs)
        }

        if self.regressor is not None:
            ml_score = round(float(self.regressor.predict(X)[0]), 2)
        else:
            ml_score = score_info["readiness_score"]

        topic_breakdown = list(profile.get("topic_breakdown") or [])
        weak_topics = _detect_weak_topics(topic_breakdown)
        topics = focus_topics or profile.get("focus_topics") or weak_topics or None

        recent_submissions = self._enrich_submissions(list(profile.get("recent_submissions") or []))
        recent_slugs = {str(item.get("title_slug") or "") for item in recent_submissions}

        recommended_problems = recommend_problems_from_catalog(
            self.catalog_df,
            readiness_level=predicted_level,
            focus_topics=topics if isinstance(topics, list) else None,
            exclude_slugs=recent_slugs,
        )

        return {
            "username": str(row["username"]),
            "classifier_model": self.classifier_name,
            "regressor_model": self.regressor_name,
            "predicted_readiness_level": predicted_level,
            "predicted_readiness_score": ml_score,
            "rule_based_readiness_level": score_info["readiness_level"],
            "rule_based_readiness_score": score_info["readiness_score"],
            "score_breakdown": score_info["breakdown"],
            "class_probabilities": prob_map,
            "profile_stats": {
                "easy_solved": int(row["easy_solved"]),
                "medium_solved": int(row["medium_solved"]),
                "hard_solved": int(row["hard_solved"]),
                "total_solved": int(row["total_solved"]),
                "acceptance_rate": round(float(row["acceptance_rate"]), 2),
                "contest_rating": round(float(row["contest_rating"]), 2),
                "contests_attended": int(row["contests_attended"]),
                "ranking": int(row["ranking"]),
                "streak_days": int(row["streak_days"]),
                "active_days_last_year": int(row["active_days_last_year"]),
                "topics_covered": int(row["topics_covered"]),
            },
            "profile_details": profile.get("profile_details"),
            "badges": list(profile.get("badges") or []),
            "languages": list(profile.get("languages") or []),
            "topic_breakdown": topic_breakdown,
            "weak_topics": weak_topics,
            "recent_submissions": recent_submissions,
            "recommendations": _build_recommendations(row, score_info["breakdown"], weak_topics),
            "recommended_problems": recommended_problems,
        }

    def predict_username(
        self,
        username_or_url: str,
        focus_topics: list[str] | None = None,
    ) -> dict[str, Any]:
        """Fetch a live public LeetCode profile and predict placement readiness + full analysis."""
        profile = fetch_leetcode_profile(username_or_url)
        return self.predict_profile(profile, focus_topics=focus_topics)
