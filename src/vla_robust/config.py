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
    """How strongly to change the agentview image during training (the ``augment`` block).

    Attributes:
        enabled: False keeps the block but changes nothing. Useful to check that the wrapper
            itself has no effect on training.
        camera_key: The one camera to augment, by its name in the dataset (before renaming).
        crop_scale: Random crop covers this range of the image area: (smallest, largest).
        crop_ratio: Range of the crop's width / height. Near 1 avoids stretching objects.
        perspective_distortion: 0 is no tilt, 1 is the strongest.
        perspective_p: Probability of applying the perspective warp to a sample.
        rotation_degrees: Rotate by a random angle in [-value, +value].
        brightness: Multiply by a random factor in [1 - value, 1 + value]. Same for contrast
            and saturation.
        contrast: See brightness.
        saturation: See brightness.
        hue: Shift the hue by a random amount in [-value, +value]; 0.5 is half the color wheel.
        noise_std: Standard deviation of the Gaussian noise, for pixels in [0, 1].
        view_dropout_p: Probability of replacing the whole agentview image with black.
        wrist_dropout_p: Probability of replacing the whole wrist image with black instead. Never
            both in one sample, so the two together must be at most 1. Optional in the YAML file,
            because it was added after Runs A and B: left out, it is 0, which is what Run B did.
        occlusion_p: Probability, for each visible camera separately, of painting one flat
            random-color rectangle into the image (Run D). Optional; left out, it is 0.
        occlusion_area: Range of that rectangle's area, as a fraction of the image area.
            Optional; it matters only when occlusion_p is above 0.
    """

    enabled: bool
    camera_key: str
    crop_scale: tuple[float, float]
    crop_ratio: tuple[float, float]
    perspective_distortion: float
    perspective_p: float
    rotation_degrees: float
    brightness: float
    contrast: float
    saturation: float
    hue: float
    noise_std: float
    view_dropout_p: float
    wrist_dropout_p: float = 0.0
    occlusion_p: float = 0.0
    occlusion_area: tuple[float, float] = (0.02, 0.16)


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
# Allowed (lowest, highest) value of each augmentation setting. The limits are what torchvision
# accepts, or beyond any useful strength; they catch typos such as 15 for 0.15.
_AUGMENT_RANGES = {
    "perspective_distortion": (0.0, 1.0),
    "perspective_p": (0.0, 1.0),
    "rotation_degrees": (0.0, 180.0),
    "brightness": (0.0, 1.0),
    "contrast": (0.0, 1.0),
    "saturation": (0.0, 1.0),
    "hue": (0.0, 0.5),
    "noise_std": (0.0, 1.0),
    "view_dropout_p": (0.0, 1.0),
}
# Added after Runs A and B. Left out of a YAML file, each takes the value that changes nothing.
_AUGMENT_OPTIONAL = {"wrist_dropout_p": 0.0, "occlusion_p": 0.0}
_AUGMENT_PAIRS = {
    "crop_scale": (0.01, 1.0),
    "crop_ratio": (0.1, 10.0),
    "occlusion_area": (0.001, 1.0),
}
_AUGMENT_OPTIONAL_PAIRS = {"occlusion_area": (0.02, 0.16)}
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

    _check_keys(raw, RunConfig, str(path), optional={"augment"})

    values: dict[str, Any] = {}
    for key in _INT_FIELDS:
        values[key] = _check_int(raw[key], f"{path}: {key}", minimum=0 if key == "seed" else 1)
    for key in _STR_FIELDS:
        values[key] = _check_str(raw[key], f"{path}: {key}")
    for key in _PATH_FIELDS:
        values[key] = Path(_check_str(raw[key], f"{path}: {key}"))
    if "augment" in raw:
        values["augment"] = _parse_augment(raw["augment"], f"{path}: augment")
    return RunConfig(**values)


def _parse_augment(raw: object, where: str) -> AugmentConfig:
    """Validate the ``augment`` block. Like the top level, every key is required."""
    if not isinstance(raw, dict):
        # Also catches `augment:` with nothing under it, which would otherwise mean "no
        # augmentation" and quietly train a second baseline.
        raise ValueError(f"{where} must be a block of 'key: value' lines, got {raw!r}")
    _check_keys(
        raw, AugmentConfig, where, optional=set(_AUGMENT_OPTIONAL) | set(_AUGMENT_OPTIONAL_PAIRS)
    )
    if not isinstance(raw["enabled"], bool):
        raise ValueError(f"{where}.enabled must be true or false, got {raw['enabled']!r}")

    values: dict[str, Any] = {
        "enabled": raw["enabled"],
        "camera_key": _check_str(raw["camera_key"], f"{where}.camera_key"),
    }
    for key, (low, high) in _AUGMENT_RANGES.items():
        values[key] = _check_number(raw[key], f"{where}.{key}", low, high)
    for key, (low, high) in _AUGMENT_PAIRS.items():
        pair = raw.get(key, list(_AUGMENT_OPTIONAL_PAIRS.get(key, ())))
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError(f"{where}.{key} must be [smallest, largest], got {pair!r}")
        first, second = (_check_number(v, f"{where}.{key}", low, high) for v in pair)
        if first > second:
            raise ValueError(f"{where}.{key} must be [smallest, largest], got {pair!r}")
        values[key] = (first, second)
    for key, default in _AUGMENT_OPTIONAL.items():
        values[key] = _check_number(raw.get(key, default), f"{where}.{key}", 0.0, 1.0)
    if values["view_dropout_p"] + values["wrist_dropout_p"] > 1.0:
        # The two never hide the same sample, so together they can cover at most every sample.
        raise ValueError(f"{where}: view_dropout_p + wrist_dropout_p must be at most 1")
    return AugmentConfig(**values)


def _check_keys(
    raw: dict[Any, Any], cls: type, where: str, optional: frozenset[str] | set[str] = frozenset()
) -> None:
    """Raise unless ``raw`` has exactly the fields of the dataclass ``cls``."""
    known = {f.name for f in fields(cls)}
    unknown = sorted(str(key) for key in raw.keys() - known)
    if unknown:
        raise ValueError(f"{where}: unknown keys {unknown}. Known keys: {sorted(known)}")
    missing = sorted(known - optional - raw.keys())
    if missing:
        raise ValueError(f"{where}: missing keys {missing}")


def _check_number(value: object, where: str, low: float, high: float) -> float:
    if not isinstance(value, int | float) or isinstance(value, bool):
        raise ValueError(f"{where} must be a number, got {value!r}")
    if not low <= value <= high:
        raise ValueError(f"{where} must be between {low} and {high}, got {value}")
    return float(value)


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
