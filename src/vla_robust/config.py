"""Typed run configs: one YAML file describes one training run.

Runs A and B must differ only in what we are testing. Keeping every setting in a YAML file, and
none in code, makes that checkable: ``diff run_a_baseline.yaml run_b_augment.yaml`` shows the
whole experiment.

Loading is strict. An unknown key, a missing key or a wrong type raises immediately, because a
typo such as ``step: 30000`` should fail in one second and not after a night of training with a
default value. For the same reason no field except ``augment`` has a default.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class AugmentConfig:
    """Agentview augmentation settings. Phase 5 adds the fields; Run A has no ``augment`` block."""


@dataclass(frozen=True)
class RunConfig:
    """Everything that defines one training run.

    Attributes:
        name: Run name; also the output folder name under ``output_root``.
        seed: Seeds the data order and the flow-matching noise.
        steps: Optimizer steps. One step trains on one batch.
        batch_size: Samples (frames) per step.
        save_freq: Save a checkpoint every this many steps (about 1.26 GB each).
        log_freq: Print a log line every this many steps.
        policy_path: Checkpoint to fine-tune from.
        policy_revision: Its pinned Hugging Face commit.
        dataset_repo_id: Training dataset.
        dataset_revision: Its pinned Hugging Face commit.
        episodes_file: JSON written by ``scripts/select_episodes.py``, relative to the repo root.
        output_root: Parent folder of the run's output folder, relative to the repo root.
        augment: Augmentation settings, or None to train on unmodified images (the baseline).
    """

    name: str
    seed: int
    steps: int
    batch_size: int
    save_freq: int
    log_freq: int
    policy_path: str
    policy_revision: str
    dataset_repo_id: str
    dataset_revision: str
    episodes_file: Path
    output_root: Path
    augment: AugmentConfig | None = None

    @property
    def output_dir(self) -> Path:
        """Where LeRobot writes checkpoints: ``<output_root>/<name>``."""
        return self.output_root / self.name


# YAML type expected for each field. YAML has no path type, so paths arrive as strings.
_INT_FIELDS = ("seed", "steps", "batch_size", "save_freq", "log_freq")
_PATH_FIELDS = ("episodes_file", "output_root")
_STR_FIELDS = ("name", "policy_path", "policy_revision", "dataset_repo_id", "dataset_revision")


def load_run_config(path: Path) -> RunConfig:
    """Read and validate a run config.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If a key is missing, unknown, of the wrong type, or out of range. The message
            names the file and the key.
    """
    raw: object = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected 'key: value' lines at the top level")

    known = {f.name for f in fields(RunConfig)}
    unknown = sorted(str(key) for key in raw.keys() - known)
    if unknown:
        raise ValueError(f"{path}: unknown keys {unknown}. Known keys: {sorted(known)}")
    missing = sorted(known - {"augment"} - raw.keys())
    if missing:
        raise ValueError(f"{path}: missing keys {missing}")
    if raw.get("augment") is not None:
        # Without this, a Run B config used before Phase 5 would quietly train a second baseline.
        raise ValueError(f"{path}: 'augment' is not implemented yet (Phase 5)")

    values: dict[str, Any] = {}
    for key in _INT_FIELDS:
        values[key] = _check_int(raw[key], f"{path}: {key}", minimum=0 if key == "seed" else 1)
    for key in _STR_FIELDS:
        values[key] = _check_str(raw[key], f"{path}: {key}")
    for key in _PATH_FIELDS:
        values[key] = Path(_check_str(raw[key], f"{path}: {key}"))
    return RunConfig(**values)


def _check_int(value: object, where: str, minimum: int) -> int:
    # bool is a subclass of int in Python, so `steps: true` would otherwise count as 1.
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{where} must be an integer, got {value!r}")
    if value < minimum:
        raise ValueError(f"{where} must be at least {minimum}, got {value}")
    return value


def _check_str(value: object, where: str) -> str:
    # An unquoted all-digit commit hash is parsed by YAML as a number; this catches that too.
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where} must be a non-empty string, got {value!r}")
    return value


@dataclass(frozen=True)
class EpisodeList:
    """The part of the episodes file that training needs."""

    episodes: list[int]
    n_frames: int

    def epochs(self, steps: int, batch_size: int) -> float:
        """How many times training sees each frame: samples drawn / frames available."""
        return steps * batch_size / self.n_frames


def load_episode_list(path: Path, cfg: RunConfig) -> EpisodeList:
    """Read the episodes file and check that it describes the dataset this run trains on.

    Episode 1300 of one dataset revision may be a different demonstration in another, so a
    mismatch is an error and not a warning.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If it was made from another dataset or revision, or lists no episodes.
    """
    record = json.loads(path.read_text(encoding="utf-8"))
    made_from = (record["dataset_repo_id"], record["dataset_revision"])
    trains_on = (cfg.dataset_repo_id, cfg.dataset_revision)
    if made_from != trains_on:
        raise ValueError(
            f"{path} was made from {made_from}, but the run trains on {trains_on}; "
            "rerun scripts/select_episodes.py"
        )
    if not record["episodes"]:
        raise ValueError(f"{path} lists no episodes")
    return EpisodeList(episodes=list(record["episodes"]), n_frames=int(record["n_frames"]))
