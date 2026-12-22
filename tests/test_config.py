"""Tests for run configs, and for the command scripts/train.py builds from them. No GPU."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import yaml

from vla_robust.config import RunConfig, load_episode_list, load_run_config

REPO_ROOT = Path(__file__).parents[1]
RUN_A = REPO_ROOT / "configs" / "runs" / "run_a_baseline.yaml"
RUN_B = REPO_ROOT / "configs" / "runs" / "run_b_augment.yaml"
RUN_C = REPO_ROOT / "configs" / "runs" / "run_c_both_dropout.yaml"
RUN_D = REPO_ROOT / "configs" / "runs" / "run_d_occlusion.yaml"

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
        ({"augment": None}, "augment must be a block"),  # must not silently train a baseline
        ({"augment": {"enabled": True}}, "augment: missing keys.*camera_key"),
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


# ---------- augment block ----------


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("view_dropout_p", 15, "view_dropout_p must be between 0.0 and 1.0"),  # meant 0.15
        ("hue", "0.05", "hue must be a number"),
        ("enabled", "yes", "enabled must be true or false"),
        ("crop_scale", 0.8, r"crop_scale must be \[smallest, largest\]"),
        ("crop_scale", [1.0, 0.8], r"crop_scale must be \[smallest, largest\]"),
        ("rotation", 5, "unknown keys.*rotation"),
        ("wrist_dropout_p", 15, "wrist_dropout_p must be between 0.0 and 1.0"),
        ("wrist_dropout_p", 0.9, r"view_dropout_p \+ wrist_dropout_p must be at most 1"),
        ("occlusion_p", 25, "occlusion_p must be between 0.0 and 1.0"),
        ("occlusion_area", [0.16, 0.02], r"occlusion_area must be \[smallest, largest\]"),
        ("occlusion_area", [0.0, 0.1], "occlusion_area must be between"),
    ],
)
def test_bad_augment_values_fail(tmp_path: Path, key: str, value: object, message: str) -> None:
    block = yaml.safe_load(RUN_B.read_text(encoding="utf-8"))["augment"]
    with pytest.raises(ValueError, match=message):
        load_run_config(write_config(tmp_path, augment={**block, key: value}))


def test_runs_a_and_b_differ_only_in_name_and_augment() -> None:
    run_a, run_b = load_run_config(RUN_A), load_run_config(RUN_B)
    assert run_a.augment is None
    assert run_b.augment is not None
    assert run_b.augment.enabled
    assert replace(run_b, name=run_a.name, augment=None) == run_a


def test_runs_b_and_c_differ_only_in_name_and_wrist_dropout() -> None:
    run_b, run_c = load_run_config(RUN_B), load_run_config(RUN_C)
    assert run_b.augment is not None and run_c.augment is not None
    assert run_b.augment.wrist_dropout_p == 0.0  # left out of Run B's file: what it trained with
    assert run_c.augment.wrist_dropout_p == 0.15
    same_augment = replace(run_c.augment, wrist_dropout_p=0.0)
    assert replace(run_c, name=run_b.name, augment=same_augment) == run_b


def test_runs_c_and_d_differ_only_in_name_and_occlusion() -> None:
    run_c, run_d = load_run_config(RUN_C), load_run_config(RUN_D)
    assert run_c.augment is not None and run_d.augment is not None
    assert run_c.augment.occlusion_p == 0.0  # left out of Run C's file: what it trained with
    assert (run_d.augment.occlusion_p, run_d.augment.occlusion_area) == (0.25, (0.02, 0.16))
    same_augment = replace(run_d.augment, occlusion_p=0.0)
    assert replace(run_d, name=run_c.name, augment=same_augment) == run_c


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


# ---------- the real commands ----------


def dry_run(run: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "scripts/train.py", "--run", str(run), "--dry-run"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )


def test_run_a_dry_run_contains_every_fixed_setting() -> None:
    result = dry_run(RUN_A)
    assert "Augmentation: off" in result.stderr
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


def test_run_b_uses_the_same_command_as_run_a() -> None:
    run_a, run_b = dry_run(RUN_A), dry_run(RUN_B)
    assert re.sub(r"\brun_b\b", "run_a", run_b.stdout) == run_a.stdout
    assert "Augmentation: on" in run_b.stderr
