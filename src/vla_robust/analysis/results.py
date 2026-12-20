"""Turn `lerobot-eval` output into tidy tables of success rates.

`lerobot-eval` writes ``eval_info.json`` with this shape (checked against real files from the
pinned LeRobot commit 09227cf):

    {"per_task": [{"task_group": "libero_spatial", "task_id": 608,
                   "metrics": {"per_episode": [{"episode_ix": 0, "success": false,
                                                "seed": 1000, ...}, ...], ...}, ...}, ...],
     "per_group": {...},
     "overall": {"n_episodes": 3, "n_success": 0, "pc_success_ci95": [0.0, 56.1], ...}}

For the camera bench, ``task_id`` is the LeRobot task id, the same number as ``lerobot_task_id``
in ``configs/eval/camera_subset.json``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from vla_robust.analysis.stats import wilson_interval

EPISODE_COLUMNS = ["task_group", "task_id", "episode", "seed", "success"]
SUMMARY_COLUMNS = ["group", "n", "n_success", "success_rate", "ci_low", "ci_high"]


@dataclass(frozen=True)
class ReportedOverall:
    """The overall numbers LeRobot computed itself, used to cross-check our own."""

    n_episodes: int
    n_success: int
    ci_low: float  # proportion in [0, 1]; eval_info.json stores percent
    ci_high: float


def _read_eval_info(eval_dir: Path) -> dict[str, Any]:
    path = eval_dir / "eval_info.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found (has the evaluation finished?)")
    info: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return info


def load_eval(eval_dir: Path) -> pd.DataFrame:
    """Read one evaluation folder into a table with one row per episode.

    Returns:
        Columns ``task_group``, ``task_id``, ``episode``, ``seed``, ``success`` (bool), sorted by
        task id and episode.

    Raises:
        FileNotFoundError: If ``eval_info.json`` is missing.
        ValueError: If the per-episode rows don't add up to LeRobot's own overall counts.
    """
    info = _read_eval_info(eval_dir)
    rows = [
        {
            "task_group": task["task_group"],
            "task_id": int(task["task_id"]),
            "episode": int(episode["episode_ix"]),
            "seed": episode["seed"],
            "success": bool(episode["success"]),
        }
        for task in info["per_task"]
        for episode in task["metrics"]["per_episode"]
    ]
    df = pd.DataFrame(rows, columns=EPISODE_COLUMNS)
    reported = read_reported_overall(eval_dir)
    if len(df) != reported.n_episodes or int(df["success"].sum()) != reported.n_success:
        raise ValueError(
            f"{eval_dir}: {len(df)} episodes / {int(df['success'].sum())} successes parsed, "
            f"but overall says {reported.n_episodes} / {reported.n_success}"
        )
    return df.sort_values(["task_id", "episode"], ignore_index=True)


def read_reported_overall(eval_dir: Path) -> ReportedOverall:
    """Read LeRobot's overall episode count, success count and 95% interval."""
    overall = _read_eval_info(eval_dir)["overall"]
    low, high = overall["pc_success_ci95"]
    return ReportedOverall(
        n_episodes=int(overall["n_episodes"]),
        n_success=int(overall["n_success"]),
        ci_low=low / 100.0,
        ci_high=high / 100.0,
    )


def difficulty_by_task_id(subset: Mapping[str, Any]) -> dict[int, int | None]:
    """Map LeRobot task id to difficulty level, from a loaded ``camera_subset.json``."""
    return {int(v["lerobot_task_id"]): v["difficulty"] for v in subset["variants"]}


def summarize(df: pd.DataFrame, subset: Mapping[str, Any] | None = None) -> pd.DataFrame:
    """Success rate, count and 95% Wilson interval, overall and (with a subset) per level.

    Args:
        df: Episode table from ``load_eval``.
        subset: Loaded ``camera_subset.json``. When given, adds one row per difficulty level.

    Returns:
        Columns ``group`` ("overall", "level_1", ...), ``n``, ``n_success``, ``success_rate``,
        ``ci_low``, ``ci_high``. Rates and bounds are proportions in [0, 1].

    Raises:
        ValueError: If ``df`` is empty, or contains task ids that are not in the subset
            (those episodes ran on tasks outside the benchmark).
    """
    if df.empty:
        raise ValueError("no episodes to summarize")
    groups: list[tuple[str, pd.Series]] = [("overall", df["success"])]

    if subset is not None:
        levels = difficulty_by_task_id(subset)
        unknown = sorted(set(df["task_id"]) - set(levels))
        if unknown:
            raise ValueError(f"task ids {unknown[:10]} are not in the subset")
        level = df["task_id"].map(levels)
        for value in sorted(level.dropna().unique()):
            groups.append((f"level_{int(value)}", df.loc[level == value, "success"]))
        if level.isna().any():
            groups.append(("level_none", df.loc[level.isna(), "success"]))

    return pd.DataFrame([_summary_row(name, s) for name, s in groups], columns=SUMMARY_COLUMNS)


def _summary_row(group: str, successes: pd.Series) -> dict[str, Any]:
    n, k = len(successes), int(successes.sum())
    low, high = wilson_interval(k, n)
    return {
        "group": group,
        "n": n,
        "n_success": k,
        "success_rate": k / n,
        "ci_low": low,
        "ci_high": high,
    }


def missing_task_ids(df: pd.DataFrame, expected: set[int]) -> list[int]:
    """Task ids that should have been evaluated but have no episodes in ``df``."""
    return sorted(expected - set(df["task_id"]))
