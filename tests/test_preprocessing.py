"""Unit tests for catalog cleaning, profile preprocessing, features, scoring, and inference."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_collection import (
    _parse_graphql_profile,
    extract_username,
    generate_synthetic_profiles,
)
from src.data_preprocessing import clean_problem_catalog, clean_profile_data
from src.feature_engineering import engineer_features, get_feature_columns
from src.model_training import train_and_select_model
from src.prediction import ReadinessPredictor, recommend_problems_from_catalog
from src.readiness_scoring import (
    add_readiness_targets,
    assign_readiness_level,
    calculate_readiness_score,
)


class TestLeetCodePipeline(unittest.TestCase):
    """Tests covering problem catalog cleaning, profile cleaning, features, scoring, and inference."""

    def test_clean_problem_catalog_deduplicates_and_parses_tags(self) -> None:
        raw_catalog = pd.DataFrame(
            [
                {
                    "question_id": 1,
                    "title": "Two Sum",
                    "title_slug": "two-sum",
                    "difficulty": "easy",
                    "category": "Algorithms",
                    "acceptance_rate": 54.5,
                    "total_accepted_raw": 1000000,
                    "total_submissions_raw": 1800000,
                    "topic_tags": "['Array', 'Hash Table']",
                    "paid_only": False,
                    "has_solution": True,
                },
                {
                    "question_id": 1,
                    "title": "Two Sum Duplicate",
                    "title_slug": "two-sum",
                    "difficulty": "Easy",
                    "category": "Algorithms",
                    "acceptance_rate": 54.5,
                    "total_accepted_raw": 1000,
                    "total_submissions_raw": 2000,
                    "topic_tags": "['Array']",
                    "paid_only": False,
                    "has_solution": False,
                },
                {
                    "question_id": 42,
                    "title": "Trapping Rain Water",
                    "title_slug": "trapping-rain-water",
                    "difficulty": "Hard",
                    "category": "Algorithms",
                    "acceptance_rate": 63.1,
                    "total_accepted_raw": 500000,
                    "total_submissions_raw": 790000,
                    "topic_tags": "['Array', 'Two Pointers', 'Stack']",
                    "paid_only": False,
                    "has_solution": True,
                },
            ]
        )
        cleaned = clean_problem_catalog(raw_catalog, output_path=None, summary_path=None)
        self.assertEqual(len(cleaned), 2)
        self.assertEqual(cleaned.iloc[0]["difficulty"], "Easy")
        self.assertEqual(cleaned.iloc[0]["topic_tags"], "Array|Hash Table")
        self.assertEqual(cleaned.iloc[1]["difficulty_weight"], 5.0)

        recs = recommend_problems_from_catalog(
            cleaned,
            readiness_level="Placement Ready",
            focus_topics=["Stack"],
            limit=2,
        )
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0]["title_slug"], "trapping-rain-water")

    def test_clean_profile_data_reconciles_bounds_and_duplicates(self) -> None:
        raw = pd.DataFrame(
            [
                {
                    "username": "alice",
                    "easy_solved": 50,
                    "medium_solved": 40,
                    "hard_solved": 5,
                    "total_solved": 999,
                    "acceptance_rate": 120.0,
                    "contest_rating": -100.0,
                    "contests_attended": 3,
                    "ranking": 150000,
                    "streak_days": -2,
                    "active_days_last_year": 400,
                    "topics_covered": 20,
                },
                {
                    "username": "alice",
                    "easy_solved": 10,
                    "medium_solved": 10,
                    "hard_solved": 0,
                    "total_solved": 20,
                    "acceptance_rate": 50.0,
                    "contest_rating": 1500.0,
                    "contests_attended": 1,
                    "ranking": 300000,
                    "streak_days": 5,
                    "active_days_last_year": 20,
                    "topics_covered": 4,
                },
                {
                    "username": "bob",
                    "easy_solved": 20,
                    "medium_solved": 10,
                    "hard_solved": 2,
                    "total_solved": 32,
                    "acceptance_rate": np.nan,
                    "contest_rating": np.nan,
                    "contests_attended": 0,
                    "ranking": 400000,
                    "streak_days": 4,
                    "active_days_last_year": 30,
                    "topics_covered": 5,
                },
            ]
        )

        cleaned = clean_profile_data(raw, output_path=None)
        self.assertEqual(len(cleaned), 2)

        alice = cleaned.loc[cleaned["username"] == "alice"].iloc[0]
        self.assertEqual(alice["total_solved"], 95)
        self.assertEqual(alice["acceptance_rate"], 100.0)
        self.assertEqual(alice["contest_rating"], 0.0)
        self.assertEqual(alice["streak_days"], 0)
        self.assertEqual(alice["active_days_last_year"], 365)
        self.assertEqual(alice["topics_covered"], 15)

        bob = cleaned.loc[cleaned["username"] == "bob"].iloc[0]
        self.assertEqual(bob["acceptance_rate"], 100.0)
        self.assertEqual(bob["contest_rating"], 0.0)

    def test_engineer_features_handles_zero_solved_safely(self) -> None:
        df = pd.DataFrame(
            [
                {
                    "username": "zero_user",
                    "easy_solved": 0,
                    "medium_solved": 0,
                    "hard_solved": 0,
                    "total_solved": 0,
                    "acceptance_rate": 0.0,
                    "contest_rating": 0.0,
                    "contests_attended": 0,
                    "ranking": 0,
                    "streak_days": 0,
                    "active_days_last_year": 0,
                    "topics_covered": 0,
                }
            ]
        )
        featured = engineer_features(df)
        for col in get_feature_columns():
            self.assertIn(col, featured.columns)
            self.assertFalse(pd.isna(featured.iloc[0][col]))
        self.assertEqual(featured.iloc[0]["weighted_problem_score"], 0.0)
        self.assertEqual(featured.iloc[0]["catalog_completion_ratio"], 0.0)

    def test_readiness_scoring_and_levels(self) -> None:
        self.assertEqual(assign_readiness_level(82.0), "Placement Ready")
        self.assertEqual(assign_readiness_level(60.0), "Interview Ready")
        self.assertEqual(assign_readiness_level(40.0), "Developing")
        self.assertEqual(assign_readiness_level(15.0), "Needs Improvement")

        strong_profile = pd.DataFrame(
            [
                {
                    "username": "strong_user",
                    "easy_solved": 180,
                    "medium_solved": 260,
                    "hard_solved": 75,
                    "total_solved": 515,
                    "acceptance_rate": 64.0,
                    "contest_rating": 1950.0,
                    "contests_attended": 25,
                    "ranking": 15000,
                    "streak_days": 85,
                    "active_days_last_year": 260,
                    "topics_covered": 14,
                }
            ]
        )
        featured = engineer_features(strong_profile)
        result = calculate_readiness_score(featured.iloc[0].to_dict())
        self.assertGreaterEqual(result["readiness_score"], 75.0)
        self.assertEqual(result["readiness_level"], "Placement Ready")

    def test_end_to_end_training_and_prediction(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            raw = generate_synthetic_profiles(
                num_samples=120,
                seed=7,
                output_path=None,
                catalog_df=pd.DataFrame(),
            )
            cleaned = clean_profile_data(raw, output_path=None)
            featured = engineer_features(cleaned)
            scored = add_readiness_targets(featured, output_path=None)

            model_path = tmp / "model.pkl"
            regressor_path = tmp / "regressor.pkl"
            meta_path = tmp / "meta.json"
            training_out = train_and_select_model(
                scored,
                model_path=model_path,
                regressor_path=regressor_path,
                metadata_path=meta_path,
            )
            self.assertTrue(model_path.exists())
            self.assertTrue(regressor_path.exists())
            self.assertTrue(meta_path.exists())
            self.assertGreater(
                training_out["metadata"]["classifier_test_metrics"][
                    training_out["metadata"]["selected_classifier"]
                ]["accuracy"],
                0.70,
            )
            self.assertGreater(
                training_out["metadata"]["regressor_test_metrics"][
                    training_out["metadata"]["selected_regressor"]
                ]["r2_score"],
                0.85,
            )

            predictor = ReadinessPredictor(
                classifier_path=model_path,
                regressor_path=regressor_path,
                catalog_path=tmp / "nonexistent_catalog.csv",
            )
            prediction = predictor.predict_profile(
                {
                    "username": "test_candidate",
                    "easy_solved": 90,
                    "medium_solved": 130,
                    "hard_solved": 25,
                    "acceptance_rate": 57.0,
                    "contest_rating": 1680.0,
                    "contests_attended": 10,
                    "ranking": 85000,
                    "streak_days": 30,
                    "active_days_last_year": 160,
                    "topics_covered": 12,
                }
            )
            self.assertIn("predicted_readiness_level", prediction)
            self.assertIn("predicted_readiness_score", prediction)
            self.assertIn("rule_based_readiness_score", prediction)
            self.assertGreaterEqual(prediction["predicted_readiness_score"], 0.0)
            self.assertLessEqual(prediction["predicted_readiness_score"], 100.0)
            self.assertAlmostEqual(
                sum(prediction["class_probabilities"].values()),
                1.0,
                places=2,
            )

    def test_extract_username_and_graphql_parser(self) -> None:
        self.assertEqual(extract_username("https://leetcode.com/u/lee215/"), "lee215")
        self.assertEqual(extract_username("https://leetcode.com/neal_wu"), "neal_wu")
        self.assertEqual(extract_username("@tourist"), "tourist")

        sample_graphql = {
            "data": {
                "matchedUser": {
                    "username": "demo_user",
                    "profile": {
                        "realName": "Demo User",
                        "userAvatar": "https://example.com/avatar.png",
                        "ranking": 12345,
                        "reputation": 42,
                        "countryName": "India",
                        "company": None,
                        "school": None,
                        "skillTags": ["python"],
                    },
                    "badges": [
                        {
                            "id": "1",
                            "displayName": "100 Days Badge",
                            "icon": "/static/images/badges/100.png",
                            "creationDate": "2026-01-10",
                        }
                    ],
                    "languageProblemCount": [{"languageName": "Python3", "problemsSolved": 85}],
                    "submitStatsGlobal": {
                        "acSubmissionNum": [
                            {"difficulty": "All", "count": 85, "submissions": 120},
                            {"difficulty": "Easy", "count": 30, "submissions": 40},
                            {"difficulty": "Medium", "count": 45, "submissions": 60},
                            {"difficulty": "Hard", "count": 10, "submissions": 20},
                        ],
                        "totalSubmissionNum": [
                            {"difficulty": "All", "count": 90, "submissions": 200},
                        ],
                    },
                    "userCalendar": {"streak": 14, "totalActiveDays": 95, "activeYears": [2026]},
                    "tagProblemCounts": {
                        "fundamental": [{"tagName": "Array", "problemsSolved": 40}],
                        "intermediate": [{"tagName": "Dynamic Programming", "problemsSolved": 12}],
                        "advanced": [],
                    },
                },
                "userContestRanking": {"attendedContestsCount": 8, "rating": 1620.5},
                "recentAcSubmissionList": [
                    {
                        "id": "99",
                        "title": "Two Sum",
                        "titleSlug": "two-sum",
                        "timestamp": "1770000000",
                        "lang": "python3",
                    }
                ],
            }
        }
        parsed = _parse_graphql_profile(sample_graphql, "demo_user")
        self.assertEqual(parsed["total_solved"], 85)
        self.assertEqual(parsed["acceptance_rate"], 60.0)
        self.assertEqual(parsed["badges"][0]["name"], "100 Days Badge")
        self.assertTrue(parsed["badges"][0]["icon"].startswith("https://leetcode.com/"))
        self.assertEqual(parsed["recent_submissions"][0]["title_slug"], "two-sum")


if __name__ == "__main__":
    unittest.main()
