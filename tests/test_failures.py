"""Tests for drawing failed episodes and counting hand-written labels."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from vla_robust.analysis.failures import FAILURE_COLUMNS, count_labels, sample_failures

IDS = list(range(600, 612))
SUBSET = {
    "variants": [
        {"lerobot_task_id": i, "difficulty": 2, "name": "x_view_15_0_100_0_0_initstate_0"}
        for i in IDS
    ]
}


@pytest.fixture
def eval_dir(tmp_path: Path) -> Path:
    for i in IDS:
        folder = tmp_path / "videos" / f"libero_spatial_{i}"
        folder.mkdir(parents=True)
        (folder / "eval_episode_0.mp4").touch()
    return tmp_path


def episodes() -> pd.DataFrame:
    """Even task ids failed, odd ones succeeded."""
    rows = [("libero_spatial", i, 0, 1000, i % 2 == 1) for i in IDS]
    return pd.DataFrame(rows, columns=["task_group", "task_id", "episode", "seed", "success"])


def test_draws_only_failures_and_is_repeatable(eval_dir: Path) -> None:
    first = sample_failures(episodes(), SUBSET, "run_a", eval_dir, n=3, seed=0)
    again = sample_failures(episodes(), SUBSET, "run_a", eval_dir, n=3, seed=0)
    assert list(first.columns) == FAILURE_COLUMNS
    assert len(first) == 3
    assert all(i % 2 == 0 for i in first["task_id"])
    assert set(first["shift"]) == {"orbit"}
    assert all(Path(video).is_file() for video in first["video"])
    pd.testing.assert_frame_equal(first, again)


def test_returns_all_failures_if_there_are_fewer_than_n(eval_dir: Path) -> None:
    assert len(sample_failures(episodes(), SUBSET, "run_a", eval_dir, n=99, seed=0)) == 6


def test_missing_video_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="no video"):
        sample_failures(episodes(), SUBSET, "run_a", tmp_path, n=3, seed=0)


def labelled(labels: list[str | None]) -> pd.DataFrame:
    return pd.DataFrame({"run": ["run_a", "run_a", "run_b"], "task_id": [1, 2, 3], "label": labels})


def test_count_labels() -> None:
    counts = count_labels(labelled(["timeout", " mislocalized ", "timeout"]))
    assert counts.loc["timeout"].to_dict() == {"run_a": 1, "run_b": 1}
    assert counts.loc["mislocalized"].to_dict() == {"run_a": 1, "run_b": 0}
    assert counts.loc["grasp_drop"].sum() == 0


@pytest.mark.parametrize(
    ("labels", "message"),
    [(["timeout", None, "other"], "1 rows have no label"), (["time out"] * 3, "unknown labels")],
)
def test_bad_labels_are_rejected(labels: list[str | None], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        count_labels(labelled(labels))
