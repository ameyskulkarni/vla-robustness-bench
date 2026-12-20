"""Pick failed episodes to watch, and count the labels written for them.

Success rates say how often a model fails; videos say why. Episodes are drawn at random with a fixed
seed, so nobody can pick convincing examples, not even by accident.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from vla_robust.eval.subsets import shift_kind

LABELS = ("mislocalized", "grasp_drop", "wrong_object", "timeout", "other")
FAILURE_COLUMNS = ["run", "task_id", "difficulty", "shift", "video", "label", "notes"]


def video_path(eval_dir: Path, task_group: str, task_id: int, episode: int = 0) -> Path:
    """Where lerobot-eval saves the video of one episode."""
    return eval_dir / "videos" / f"{task_group}_{task_id}" / f"eval_episode_{episode}.mp4"


def sample_failures(
    df: pd.DataFrame, subset: Mapping[str, Any], run: str, eval_dir: Path, n: int, seed: int
) -> pd.DataFrame:
    """Draw up to ``n`` failed camera episodes of one run, with empty label columns.

    Args:
        df: Episode table from ``load_eval``.
        subset: Loaded ``camera_subset.json``, for each variant's difficulty and kind of shift.
        run: Run name, written to the ``run`` column.
        eval_dir: The evaluation folder, for the video paths.
        n: Number of failures to draw. If there are fewer, all of them are returned.
        seed: Seed of the random draw.

    Raises:
        FileNotFoundError: If the video of a drawn episode is missing.
    """
    variants = {int(v["lerobot_task_id"]): v for v in subset["variants"]}
    failed = df[~df["success"]]
    drawn = failed.sample(n=min(n, len(failed)), random_state=seed).sort_values("task_id")
    rows = []
    for episode in drawn.itertuples():
        variant = variants[episode.task_id]
        video = video_path(eval_dir, episode.task_group, episode.task_id, episode.episode)
        if not video.is_file():
            raise FileNotFoundError(f"no video at {video}")
        rows.append(
            {
                "run": run,
                "task_id": episode.task_id,
                "difficulty": variant["difficulty"],
                "shift": shift_kind(variant["name"]),
                "video": str(video),
                "label": "",
                "notes": "",
            }
        )
    return pd.DataFrame(rows, columns=FAILURE_COLUMNS)


def count_labels(labelled: pd.DataFrame) -> pd.DataFrame:
    """Count labels per run: one row per label, one column per run.

    Raises:
        ValueError: If a row has no label, or one that is not in ``LABELS``.
    """
    labels = labelled["label"].fillna("").str.strip()
    missing = labelled.loc[labels == "", "task_id"].tolist()
    if missing:
        raise ValueError(f"{len(missing)} rows have no label yet, e.g. task ids {missing[:5]}")
    unknown = sorted(set(labels) - set(LABELS))
    if unknown:
        raise ValueError(f"unknown labels {unknown}; use one of {list(LABELS)}")
    counts = pd.crosstab(labels, labelled["run"])
    return counts.reindex(LABELS, fill_value=0)
