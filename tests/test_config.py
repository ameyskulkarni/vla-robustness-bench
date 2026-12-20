"""Tests for run configs, and for the command scripts/train.py builds from them. No GPU."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from vla_robust.config import RunConfig, load_episode_list, load_run_config

REPO_ROOT = Path(__file__).parents[1]
RUN_A = REPO_ROOT / "configs" / "runs" / "run_a_baseline.yaml"

VALID: dict[str, Any] = {
    "name": "test_run",
    "seed": 1,
    "steps": 100,
    "batch_size": 4,
    "save_freq": 50,
    "log_freq": 10,
    "policy_path": "org/policy",
    "policy_revision": "abc",
    "dataset_repo_id": "org/data",
    "dataset_revision": "def",
    "episodes_file": "episodes.json",
    "output_root": "outputs/train",
}


def write_config(tmp_path: Path, **changes: Any) -> Path:
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump({**VALID, **changes}), encoding="utf-8")
    return path


def write_episodes(tmp_path: Path, **changes: Any) -> Path:
    record = {
        "dataset_repo_id": "org/data",
        "dataset_revision": "def",
        "episodes": [3, 4],
        "n_frames": 200,
    }
    path = tmp_path / "episodes.json"
    path.write_text(json.dumps({**record, **changes}), encoding="utf-8")
    return path


# ---------- run config ----------


def test_valid_config_loads_with_types(tmp_path: Path) -> None:
    cfg = load_run_config(write_config(tmp_path))
    assert isinstance(cfg, RunConfig)
    assert cfg.steps == 100
    assert cfg.episodes_file == Path("episodes.json")
    assert cfg.output_dir == Path("outputs/train/test_run")
    assert cfg.augment is None


@pytest.mark.parametrize("key", sorted(VALID))
def test_every_field_is_required(tmp_path: Path, key: str) -> None:
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump({k: v for k, v in VALID.items() if k != key}))
    with pytest.raises(ValueError, match=f"missing keys.*{key}"):
        load_run_config(path)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"step": 100}, "unknown keys.*step"),  # typo for `steps`
        ({"steps": "100"}, "steps must be an integer"),
        ({"steps": 2.5}, "steps must be an integer"),
        ({"steps": True}, "steps must be an integer"),  # bool counts as int in Python
        ({"batch_size": 0}, "batch_size must be at least 1"),
        ({"policy_revision": 12345}, "policy_revision must be a non-empty string"),
        ({"name": " "}, "name must be a non-empty string"),
        ({"augment": {"enabled": True}}, "Phase 5"),  # must not silently train a baseline
    ],
)
def test_bad_values_fail_with_a_clear_message(
    tmp_path: Path, changes: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        load_run_config(write_config(tmp_path, **changes))


def test_file_without_keys_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "run.yaml"
    path.write_text("just text")
    with pytest.raises(ValueError, match="key: value"):
        load_run_config(path)


# ---------- episode list ----------


def test_episode_list_and_epochs(tmp_path: Path) -> None:
    cfg = load_run_config(write_config(tmp_path))
    episode_list = load_episode_list(write_episodes(tmp_path), cfg)
    assert episode_list.episodes == [3, 4]
    assert episode_list.epochs(steps=100, batch_size=4) == 2.0  # 400 samples / 200 frames


def test_episode_list_from_another_revision_is_rejected(tmp_path: Path) -> None:
    cfg = load_run_config(write_config(tmp_path))
    with pytest.raises(ValueError, match="rerun scripts/select_episodes.py"):
        load_episode_list(write_episodes(tmp_path, dataset_revision="other"), cfg)


def test_empty_episode_list_is_rejected(tmp_path: Path) -> None:
    cfg = load_run_config(write_config(tmp_path))
    with pytest.raises(ValueError, match="lists no episodes"):
        load_episode_list(write_episodes(tmp_path, episodes=[]), cfg)


# ---------- the real Run A command ----------


def test_run_a_dry_run_contains_every_fixed_setting() -> None:
    result = subprocess.run(
        [sys.executable, "scripts/train.py", "--run", str(RUN_A), "--dry-run"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    for expected in (
        "--policy.path=lerobot/smolvla_base",
        '"observation.images.image": "observation.images.camera1"',
        '"observation.images.image2": "observation.images.camera2"',
        "--policy.input_features=null",  # without it, lerobot-eval rejects the checkpoint
        "# 432 episodes",
        "--accelerator.mixed_precision=bf16",
        "--seed=1000",
        "--batch_size=32",
        "--output_dir=outputs/train/run_a",
    ):
        assert expected in result.stdout
    assert "--policy.dtype" not in result.stdout  # bf16 weights lose small updates
