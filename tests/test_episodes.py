"""Tests for matching episodes to a suite. Uses a tiny fake dataset, no LIBERO or download."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from vla_robust.data.episodes import select_episodes

COMMITTED = Path(__file__).parents[1] / "configs" / "data" / "spatial_episodes.json"

TASK_INDEX = {"open the drawer": 0, "bowl on stove": 1, "bowl on box": 2, "never recorded": 3}

# episode -> (task_index, number of frames). Episodes of one task are not next to each other.
EPISODES = {0: (0, 2), 1: (1, 3), 2: (2, 4), 3: (1, 5)}


def frame_table(episodes: dict[int, tuple[int, int]]) -> pd.DataFrame:
    """One row per frame, like the dataset's data/*.parquet files."""
    rows = [(ep, task) for ep, (task, length) in episodes.items() for _ in range(length)]
    return pd.DataFrame(rows, columns=["episode_index", "task_index"])


def test_selects_only_the_suites_episodes() -> None:
    selection = select_episodes(TASK_INDEX, frame_table(EPISODES), ["bowl on box", "bowl on stove"])
    assert selection.episodes == [1, 2, 3]
    assert selection.episodes_per_task == {"bowl on box": 1, "bowl on stove": 2}
    assert selection.n_frames == 3 + 4 + 5


def test_result_is_json_serializable() -> None:
    # pandas returns numpy integers, which json rejects; the function must convert them.
    selection = select_episodes(TASK_INDEX, frame_table(EPISODES), ["bowl on stove"])
    assert json.dumps([selection.episodes, selection.episodes_per_task, selection.n_frames])


def test_match_is_exact() -> None:
    with pytest.raises(ValueError, match="not in the dataset"):
        select_episodes(TASK_INDEX, frame_table(EPISODES), ["bowl"])


def test_task_without_episodes_is_an_error() -> None:
    with pytest.raises(ValueError, match="no episodes.*never recorded"):
        select_episodes(TASK_INDEX, frame_table(EPISODES), ["bowl on box", "never recorded"])


def test_episode_with_two_tasks_is_an_error() -> None:
    frames = pd.DataFrame({"episode_index": [0, 0], "task_index": [1, 2]})
    with pytest.raises(ValueError, match="more than one task"):
        select_episodes(TASK_INDEX, frames, ["bowl on stove"])


def test_committed_spatial_episodes_are_consistent() -> None:
    record = json.loads(COMMITTED.read_text(encoding="utf-8"))
    episodes = record["episodes"]
    assert episodes == sorted(set(episodes))
    assert record["n_episodes"] == len(episodes) == sum(record["episodes_per_task"].values())
    assert len(record["episodes_per_task"]) == 10  # every LIBERO-Spatial task is covered
