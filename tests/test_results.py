"""Tests for parsing eval_info.json and summarizing per difficulty level. No simulator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from vla_robust.analysis.results import (
    load_eval,
    missing_task_ids,
    read_reported_overall,
    summarize,
)
from vla_robust.analysis.stats import wilson_interval

# task id -> per-episode successes. Same shape as a real camera run (1 episode per variant).
OUTCOMES = {608: [True], 609: [False], 610: [True], 700: [False], 701: [False]}
SUBSET = {
    "variants": [
        {"lerobot_task_id": 608, "difficulty": 1},
        {"lerobot_task_id": 609, "difficulty": 1},
        {"lerobot_task_id": 610, "difficulty": 1},
        {"lerobot_task_id": 700, "difficulty": 3},
        {"lerobot_task_id": 701, "difficulty": 3},
        {"lerobot_task_id": 702, "difficulty": 3},  # in the subset but never evaluated
    ]
}


def fake_eval_info(
    outcomes: dict[int, list[bool]], *, overall_n: int | None = None
) -> dict[str, Any]:
    """Build an eval_info.json with the same keys as a real lerobot-eval output."""
    per_task = [
        {
            "task_group": "libero_spatial",
            "task_id": task_id,
            "metrics": {
                "successes": successes,
                "per_episode": [
                    {"episode_ix": i, "sum_reward": float(s), "success": s, "seed": 1000 + i}
                    for i, s in enumerate(successes)
                ],
            },
        }
        for task_id, successes in outcomes.items()
    ]
    flat = [s for successes in outcomes.values() for s in successes]
    low, high = wilson_interval(sum(flat), len(flat))
    overall = {
        "n_episodes": len(flat) if overall_n is None else overall_n,
        "n_success": sum(flat),
        "pc_success": 100 * sum(flat) / len(flat),
        "pc_success_ci95": [100 * low, 100 * high],
    }
    return {"per_task": per_task, "per_group": {}, "overall": overall}


def write_eval(tmp_path: Path, info: dict[str, Any]) -> Path:
    (tmp_path / "eval_info.json").write_text(json.dumps(info), encoding="utf-8")
    return tmp_path


def test_load_eval_gives_one_row_per_episode(tmp_path: Path) -> None:
    df = load_eval(write_eval(tmp_path, fake_eval_info({1: [True, False], 0: [True]})))
    assert list(df.columns) == ["task_group", "task_id", "episode", "seed", "success"]
    assert df[["task_id", "episode"]].values.tolist() == [[0, 0], [1, 0], [1, 1]]  # sorted
    assert df["success"].tolist() == [True, True, False]


def test_load_eval_rejects_counts_that_disagree_with_overall(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="overall says"):
        load_eval(write_eval(tmp_path, fake_eval_info(OUTCOMES, overall_n=99)))


def test_load_eval_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_eval(tmp_path)


def test_reported_overall_converts_percent_to_proportion(tmp_path: Path) -> None:
    reported = read_reported_overall(write_eval(tmp_path, fake_eval_info(OUTCOMES)))
    assert (reported.n_episodes, reported.n_success) == (5, 2)
    assert (reported.ci_low, reported.ci_high) == pytest.approx(wilson_interval(2, 5))


def test_summarize_overall_only_without_subset(tmp_path: Path) -> None:
    summary = summarize(load_eval(write_eval(tmp_path, fake_eval_info(OUTCOMES))))
    assert summary["group"].tolist() == ["overall"]
    row = summary.iloc[0]
    assert (row["n"], row["n_success"], row["success_rate"]) == (5, 2, 0.4)


def test_summarize_per_level(tmp_path: Path) -> None:
    summary = summarize(load_eval(write_eval(tmp_path, fake_eval_info(OUTCOMES))), SUBSET)
    by_group = summary.set_index("group")
    assert summary["group"].tolist() == ["overall", "level_1", "level_3"]
    assert by_group.loc["level_1", ["n", "n_success"]].tolist() == [3, 2]
    assert by_group.loc["level_3", ["n", "n_success"]].tolist() == [2, 0]
    low, high = wilson_interval(2, 3)
    assert by_group.loc["level_1", "ci_low"] == pytest.approx(low)
    assert by_group.loc["level_1", "ci_high"] == pytest.approx(high)


def test_summarize_rejects_tasks_outside_subset(tmp_path: Path) -> None:
    df = load_eval(write_eval(tmp_path, fake_eval_info({608: [True], 5: [True]})))
    with pytest.raises(ValueError, match="not in the subset"):
        summarize(df, SUBSET)


def test_missing_task_ids(tmp_path: Path) -> None:
    df = load_eval(write_eval(tmp_path, fake_eval_info(OUTCOMES)))
    expected = {int(v["lerobot_task_id"]) for v in SUBSET["variants"]}
    assert missing_task_ids(df, expected) == [702]
