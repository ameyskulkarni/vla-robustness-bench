"""Pick the training episodes that belong to one LIBERO suite.

`lerobot/libero` mixes all four LIBERO suites: 1,693 episodes of 40 tasks. Runs A and B train on
LIBERO-Spatial only, so we need the indices of its episodes for ``--dataset.episodes``.

The dataset does not say which suite an episode came from. The link has three steps:

    LIBERO's benchmark:          suite         -> its 10 task sentences
    dataset meta/tasks.parquet:  task sentence -> task_index
    dataset data/*.parquet:      every frame   -> (episode_index, task_index)

The third step reads the frame table because, at the pinned revision, ``meta/episodes`` has no
per-episode task column.

Matching is on the exact sentence and strict: a task with no episodes raises an error. A silently
missing task would train a policy that never saw one of the tasks it is evaluated on.

Only ``suite_task_names`` (imports LIBERO) and ``read_task_tables`` (reads or downloads the
dataset) touch the outside world. The matching itself is pure, so tests need neither.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class EpisodeSelection:
    """The episodes of one suite.

    Attributes:
        episodes: Episode indices into the full dataset, sorted and unique.
        episodes_per_task: Task sentence to number of episodes, in the suite's task order.
        n_frames: Total frames in those episodes. One frame is one training sample, so this is
            the number needed to convert training steps to epochs.
    """

    episodes: list[int]
    episodes_per_task: dict[str, int]
    n_frames: int


def suite_task_names(suite: str) -> list[str]:
    """Return the task sentences of a LIBERO suite, in LIBERO's own task order.

    Raises:
        ValueError: If LIBERO has no suite with this name.
    """
    # Imported here, not at the top: LIBERO is slow to import and only this function needs it.
    from libero.libero import benchmark

    suites = benchmark.get_benchmark_dict()
    if suite not in suites:
        raise ValueError(f"Unknown suite {suite!r}. Available: {sorted(suites)}")
    tasks = suites[suite]()
    return [tasks.get_task(i).language for i in range(tasks.n_tasks)]


def read_task_tables(repo_id: str, revision: str) -> tuple[dict[str, int], pd.DataFrame]:
    """Read the task list and the frame-to-task table of a LeRobot dataset.

    Uses LeRobot's own cache folder, so files already downloaded for training are reused. Videos
    are never downloaded here.

    Returns:
        The task sentence to ``task_index`` mapping, and a frame table with one row per frame and
        the columns ``episode_index`` and ``task_index``.
    """
    from huggingface_hub import snapshot_download
    from lerobot.utils.constants import HF_LEROBOT_HUB_CACHE

    root = Path(
        snapshot_download(
            repo_id,
            repo_type="dataset",
            revision=revision,
            cache_dir=HF_LEROBOT_HUB_CACHE,
            allow_patterns=["meta/*", "data/*"],
        )
    )
    tasks = pd.read_parquet(root / "meta" / "tasks.parquet")  # index: sentence
    task_index = {str(name): int(i) for name, i in tasks["task_index"].items()}

    # Reading two small columns skips the state and action arrays.
    columns = ["episode_index", "task_index"]
    files = sorted((root / "data").rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no data/*.parquet files under {root}")
    frames = pd.concat([pd.read_parquet(f, columns=columns) for f in files], ignore_index=True)
    return task_index, frames


def select_episodes(
    task_index: dict[str, int], frames: pd.DataFrame, task_names: Sequence[str]
) -> EpisodeSelection:
    """Select every episode whose task is one of ``task_names``.

    Args:
        task_index: Task sentence to ``task_index``, from ``read_task_tables``.
        frames: One row per frame with ``episode_index`` and ``task_index``.
        task_names: The suite's task sentences.

    Raises:
        ValueError: If a task is not in the dataset or has no episodes, or if an episode contains
            more than one task.
    """
    unknown = [name for name in task_names if name not in task_index]
    if unknown:
        raise ValueError(f"tasks not in the dataset: {unknown}")

    by_episode = frames.groupby("episode_index")["task_index"]
    if (by_episode.nunique() > 1).any():
        raise ValueError("some episodes contain more than one task; cannot assign them to a suite")
    episode_task = by_episode.first()  # episode_index -> task_index
    episode_length = by_episode.size()  # episode_index -> number of frames

    per_task = {name: int((episode_task == task_index[name]).sum()) for name in task_names}
    empty = [name for name, count in per_task.items() if count == 0]
    if empty:
        raise ValueError(f"tasks with no episodes: {empty}")

    wanted = {task_index[name] for name in task_names}
    episodes = sorted(int(e) for e in episode_task.index[episode_task.isin(wanted)])
    return EpisodeSelection(
        episodes=episodes,
        episodes_per_task=per_task,
        n_frames=int(episode_length.loc[episodes].sum()),
    )
