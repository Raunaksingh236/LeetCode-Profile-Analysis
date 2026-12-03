"""Collect LeetCode profile data, load the problem catalog, and generate calibrated datasets."""

from __future__ import annotations

import ast
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from config.config import (
    DEFAULT_CATALOG_COUNTS,
    LEETCODE_GRAPHQL_URL,
    PROBLEM_CATALOG_RAW_FILE,
    RANDOM_SEED,
    RAW_DATA_FILE,
    REQUEST_TIMEOUT_SECONDS,
    SYNTHETIC_DATASET_SIZE,
    TOTAL_CORE_TOPICS,
)

USER_PROFILE_QUERY = """
query getUserProfile($username: String!) {
  matchedUser(username: $username) {
    username
    profile {
      realName
      userAvatar
      ranking
      reputation
      countryName
      company
      school
      skillTags
    }
    badges {
      id
      displayName
      icon
      creationDate
    }
    languageProblemCount {
      languageName
      problemsSolved
    }
    submitStatsGlobal {
      acSubmissionNum {
        difficulty
        count
        submissions
      }
      totalSubmissionNum {
        difficulty
        count
        submissions
      }
    }
    userCalendar {
      streak
      totalActiveDays
      activeYears
      submissionCalendar
    }
    tagProblemCounts {
      fundamental {
        tagName
        problemsSolved
      }
      intermediate {
        tagName
        problemsSolved
      }
      advanced {
        tagName
        problemsSolved
      }
    }
  }
  userContestRanking(username: $username) {
    attendedContestsCount
    rating
    globalRanking
    topPercentage
  }
  recentAcSubmissionList(username: $username, limit: 15) {
    id
    title
    titleSlug
    timestamp
    lang
  }
}
"""


def extract_username(username_or_url: str) -> str:
    """Extract a LeetCode username from either a raw handle or a LeetCode profile URL."""
    text = username_or_url.strip()
    if not text:
        raise ValueError("Username cannot be empty.")

    url_match = re.search(
        r"(?:https?://)?(?:www\.)?leetcode\.com/(?:u/)?([A-Za-z0-9_.-]+)",
        text,
        flags=re.IGNORECASE,
    )
    if url_match:
        return url_match.group(1).strip("/")

    return text.lstrip("@").strip("/")


def _normalize_icon_url(icon: str | None) -> str:
    if not icon:
        return ""
    if icon.startswith("http://") or icon.startswith("https://"):
        return icon
    if icon.startswith("/"):
        return f"https://leetcode.com{icon}"
    return f"https://leetcode.com/{icon}"


def load_problem_catalog(path: Path = PROBLEM_CATALOG_RAW_FILE) -> pd.DataFrame:
    """Load the LeetCode problem catalog CSV if present."""
    if not path.exists():
        raise FileNotFoundError(f"Problem catalog dataset not found at: {path}")
    return pd.read_csv(path)


def extract_catalog_statistics(catalog_df: pd.DataFrame | None = None) -> dict[str, Any]:
    """Summarize difficulty counts and average acceptance rates from the problem catalog."""
    if catalog_df is None or catalog_df.empty:
        return {
            "counts": dict(DEFAULT_CATALOG_COUNTS),
            "mean_acceptance": {"Easy": 67.6, "Medium": 55.9, "Hard": 45.2},
            "unique_topics": 71,
        }

    diff_counts = catalog_df["difficulty"].value_counts().to_dict()
    counts = {
        "Easy": int(diff_counts.get("Easy", DEFAULT_CATALOG_COUNTS["Easy"])),
        "Medium": int(diff_counts.get("Medium", DEFAULT_CATALOG_COUNTS["Medium"])),
        "Hard": int(diff_counts.get("Hard", DEFAULT_CATALOG_COUNTS["Hard"])),
        "Total": int(len(catalog_df)),
    }

    mean_acc = (
        catalog_df.groupby("difficulty")["acceptance_rate"]
        .mean()
        .to_dict()
    )

    unique_tags: set[str] = set()
    if "topic_tags" in catalog_df.columns:
        for raw_tags in catalog_df["topic_tags"].dropna():
            try:
                parsed = (
                    ast.literal_eval(raw_tags)
                    if isinstance(raw_tags, str) and raw_tags.startswith("[")
                    else str(raw_tags).split("|")
                )
                for tag in parsed:
                    clean_tag = str(tag).strip()
                    if clean_tag:
                        unique_tags.add(clean_tag)
            except (ValueError, SyntaxError):
                continue

    return {
        "counts": counts,
        "mean_acceptance": {
            "Easy": float(mean_acc.get("Easy", 67.6)),
            "Medium": float(mean_acc.get("Medium", 55.9)),
            "Hard": float(mean_acc.get("Hard", 45.2)),
        },
        "unique_topics": len(unique_tags) or 71,
    }


def _parse_graphql_profile(payload: dict[str, Any], username: str) -> dict[str, Any]:
    """Normalize LeetCode GraphQL response into stats, badges, topics, and recent submissions."""
    data = payload.get("data") or {}
    user = data.get("matchedUser")
    if not user:
        raise ValueError(f"LeetCode user '{username}' was not found.")

    stats = user.get("submitStatsGlobal") or {}
    ac_counts = {
        item["difficulty"]: item
        for item in stats.get("acSubmissionNum", [])
        if "difficulty" in item
    }
    total_counts = {
        item["difficulty"]: item
        for item in stats.get("totalSubmissionNum", [])
        if "difficulty" in item
    }

    easy_solved = int((ac_counts.get("Easy") or {}).get("count", 0))
    medium_solved = int((ac_counts.get("Medium") or {}).get("count", 0))
    hard_solved = int((ac_counts.get("Hard") or {}).get("count", 0))
    total_solved = easy_solved + medium_solved + hard_solved

    all_ac_subs = float((ac_counts.get("All") or {}).get("submissions", 0))
    all_total_subs = float((total_counts.get("All") or {}).get("submissions", 0))
    acceptance_rate = (
        round((all_ac_subs / all_total_subs) * 100.0, 2) if all_total_subs > 0 else 0.0
    )

    calendar = user.get("userCalendar") or {}
    streak_days = int(calendar.get("streak") or 0)
    active_days = int(calendar.get("totalActiveDays") or 0)
    if active_days == 0 and calendar.get("submissionCalendar"):
        try:
            sub_cal = json.loads(calendar["submissionCalendar"])
            active_days = len(sub_cal)
        except (TypeError, ValueError):
            active_days = 0

    tag_counts = user.get("tagProblemCounts") or {}
    topic_breakdown: list[dict[str, Any]] = []
    practiced_tags: set[str] = set()
    for level in ("fundamental", "intermediate", "advanced"):
        for tag in tag_counts.get(level) or []:
            solved_count = int(tag.get("problemsSolved", 0))
            tag_name = str(tag.get("tagName", "")).strip()
            if tag_name and solved_count > 0:
                practiced_tags.add(tag_name)
                topic_breakdown.append(
                    {
                        "topic": tag_name,
                        "level": level,
                        "problems_solved": solved_count,
                    }
                )
    topic_breakdown.sort(key=lambda item: item["problems_solved"], reverse=True)

    badges = [
        {
            "id": str(b.get("id") or ""),
            "name": str(b.get("displayName") or ""),
            "icon": _normalize_icon_url(b.get("icon")),
            "creation_date": str(b.get("creationDate") or ""),
        }
        for b in (user.get("badges") or [])
    ]

    languages = sorted(
        [
            {
                "language": str(lang.get("languageName") or ""),
                "problems_solved": int(lang.get("problemsSolved") or 0),
            }
            for lang in (user.get("languageProblemCount") or [])
            if int(lang.get("problemsSolved") or 0) > 0
        ],
        key=lambda item: item["problems_solved"],
        reverse=True,
    )

    recent_submissions: list[dict[str, Any]] = []
    for sub in data.get("recentAcSubmissionList") or []:
        ts_raw = sub.get("timestamp")
        submitted_at = ""
        if ts_raw:
            try:
                submitted_at = datetime.fromtimestamp(
                    int(ts_raw), tz=timezone.utc
                ).strftime("%Y-%m-%d %H:%M UTC")
            except (ValueError, TypeError):
                submitted_at = str(ts_raw)
        slug = str(sub.get("titleSlug") or "")
        recent_submissions.append(
            {
                "id": str(sub.get("id") or ""),
                "title": str(sub.get("title") or ""),
                "title_slug": slug,
                "lang": str(sub.get("lang") or ""),
                "submitted_at": submitted_at,
                "url": f"https://leetcode.com/problems/{slug}/" if slug else "",
            }
        )

    contest = data.get("userContestRanking") or {}
    profile_meta = user.get("profile") or {}
    resolved_username = str(user.get("username") or username)

    return {
        "username": resolved_username,
        "easy_solved": easy_solved,
        "medium_solved": medium_solved,
        "hard_solved": hard_solved,
        "total_solved": total_solved,
        "acceptance_rate": acceptance_rate,
        "contest_rating": round(float(contest.get("rating") or 0.0), 2),
        "contests_attended": int(contest.get("attendedContestsCount") or 0),
        "ranking": int(profile_meta.get("ranking") or 0),
        "streak_days": streak_days,
        "active_days_last_year": active_days,
        "topics_covered": min(len(practiced_tags), TOTAL_CORE_TOPICS),
        "profile_details": {
            "real_name": str(profile_meta.get("realName") or resolved_username),
            "avatar": str(profile_meta.get("userAvatar") or ""),
            "reputation": int(profile_meta.get("reputation") or 0),
            "country": str(profile_meta.get("countryName") or ""),
            "company": str(profile_meta.get("company") or ""),
            "school": str(profile_meta.get("school") or ""),
            "skill_tags": list(profile_meta.get("skillTags") or []),
            "active_years": list(calendar.get("activeYears") or []),
            "contest_global_ranking": int(contest.get("globalRanking") or 0),
            "contest_top_percentage": float(contest.get("topPercentage") or 0.0),
            "profile_url": f"https://leetcode.com/u/{resolved_username}/",
        },
        "badges": badges,
        "languages": languages,
        "topic_breakdown": topic_breakdown,
        "recent_submissions": recent_submissions,
    }


def fetch_leetcode_profile(
    username_or_url: str,
    timeout: int = REQUEST_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Fetch full publicly available LeetCode statistics, badges, topics, and submissions."""
    clean_username = extract_username(username_or_url)

    headers = {
        "Content-Type": "application/json",
        "Referer": f"https://leetcode.com/u/{clean_username}/",
        "User-Agent": "Mozilla/5.0 (compatible; LeetCode-Profile-Analysis/1.0)",
    }
    body = {
        "query": USER_PROFILE_QUERY,
        "variables": {"username": clean_username},
    }

    response = requests.post(
        LEETCODE_GRAPHQL_URL,
        json=body,
        headers=headers,
        timeout=timeout,
    )
    response.raise_for_status()
    payload = response.json()
    if payload.get("errors"):
        raise RuntimeError(f"GraphQL error for '{clean_username}': {payload['errors']}")

    return _parse_graphql_profile(payload, clean_username)


def collect_profiles_for_usernames(
    usernames: list[str],
    output_path: Path | None = None,
) -> pd.DataFrame:
    """Collect public numeric summary stats for a list of usernames, skipping failures."""
    scalar_keys = (
        "username",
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
    records: list[dict[str, Any]] = []
    for name in usernames:
        try:
            full = fetch_leetcode_profile(name)
            records.append({k: full[k] for k in scalar_keys})
        except (requests.RequestException, ValueError, RuntimeError):
            continue

    df = pd.DataFrame(records)
    if output_path is not None and not df.empty:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
    return df


def generate_synthetic_profiles(
    num_samples: int = SYNTHETIC_DATASET_SIZE,
    seed: int = RANDOM_SEED,
    output_path: Path | None = RAW_DATA_FILE,
    catalog_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Generate realistic candidate profiles calibrated against the LeetCode problem catalog."""
    if catalog_df is None and PROBLEM_CATALOG_RAW_FILE.exists():
        catalog_df = load_problem_catalog(PROBLEM_CATALOG_RAW_FILE)

    stats = extract_catalog_statistics(catalog_df)
    counts = stats["counts"]
    mean_acc = stats["mean_acceptance"]

    rng = np.random.default_rng(seed)

    tier_weights = [0.25, 0.30, 0.25, 0.20]
    tiers = rng.choice([0, 1, 2, 3], size=num_samples, p=tier_weights)

    easy_ranges = [
        (8, min(65, counts["Easy"])),
        (45, min(130, counts["Easy"])),
        (90, min(220, counts["Easy"])),
        (140, min(340, counts["Easy"])),
    ]
    medium_ranges = [
        (2, min(30, counts["Medium"])),
        (30, min(115, counts["Medium"])),
        (100, min(250, counts["Medium"])),
        (210, min(480, counts["Medium"])),
    ]
    hard_ranges = [
        (0, min(6, counts["Hard"])),
        (2, min(24, counts["Hard"])),
        (18, min(70, counts["Hard"])),
        (55, min(185, counts["Hard"])),
    ]
    rating_ranges = [(0, 1450), (1350, 1620), (1580, 1880), (1850, 2450)]
    contest_ranges = [(0, 3), (1, 10), (6, 25), (15, 65)]
    streak_ranges = [(0, 12), (5, 35), (15, 75), (35, 180)]
    active_ranges = [(5, 55), (40, 130), (100, 230), (180, 350)]
    topic_ranges = [(2, 7), (6, 11), (10, 14), (13, TOTAL_CORE_TOPICS + 1)]
    skill_acc_offset = [-16.0, -7.0, 2.0, 9.0]

    rows: list[dict[str, Any]] = []
    for idx, tier in enumerate(tiers):
        easy = int(rng.integers(*easy_ranges[tier]))
        medium = int(rng.integers(*medium_ranges[tier]))
        hard = int(rng.integers(*hard_ranges[tier]))
        total = max(easy + medium + hard, 1)

        catalog_expected_acc = (
            easy * mean_acc["Easy"]
            + medium * mean_acc["Medium"]
            + hard * mean_acc["Hard"]
        ) / total
        acceptance = float(
            np.clip(
                rng.normal(catalog_expected_acc + skill_acc_offset[tier], 6.0),
                18.0,
                95.0,
            )
        )

        contests = int(rng.integers(*contest_ranges[tier]))
        rating = float(rng.uniform(*rating_ranges[tier])) if contests > 0 else 0.0
        streak = int(rng.integers(*streak_ranges[tier]))
        active_days = int(min(365, max(streak, rng.integers(*active_ranges[tier]))))
        topics = int(min(TOTAL_CORE_TOPICS, rng.integers(*topic_ranges[tier])))

        weighted = easy + 2.5 * medium + 5.0 * hard
        ranking = int(max(150, 800000 / (1.0 + weighted / 35.0) + rng.normal(0, 12000)))

        rows.append(
            {
                "username": f"coder_{idx + 1:04d}",
                "easy_solved": easy,
                "medium_solved": medium,
                "hard_solved": hard,
                "total_solved": easy + medium + hard,
                "acceptance_rate": round(acceptance, 2),
                "contest_rating": round(rating, 2),
                "contests_attended": contests,
                "ranking": ranking,
                "streak_days": streak,
                "active_days_last_year": active_days,
                "topics_covered": topics,
            }
        )

    df = pd.DataFrame(rows)

    if num_samples >= 20:
        missing_idx = rng.choice(num_samples, size=max(3, num_samples // 40), replace=False)
        df.loc[missing_idx[: len(missing_idx) // 2], "acceptance_rate"] = np.nan
        df.loc[missing_idx[len(missing_idx) // 2 :], "contest_rating"] = np.nan

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)

    return df
