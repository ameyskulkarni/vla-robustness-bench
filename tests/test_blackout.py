"""Tests for hiding one camera from the policy."""

from __future__ import annotations

import pytest
import torch

from vla_robust.eval.blackout import CAMERAS, blacken, pop_blackout_flag


def test_flag_is_removed_and_returned() -> None:
    assert pop_blackout_flag(["--seed=1", "--blackout=wrist"]) == ("wrist", ["--seed=1"])


def test_no_flag_changes_nothing() -> None:
    assert pop_blackout_flag(["--seed=1"]) == (None, ["--seed=1"])


@pytest.mark.parametrize("args", [["--blackout"], ["--blackout=top"], ["--blackout=wrist"] * 2])
def test_bad_flag_is_an_error(args: list[str]) -> None:
    with pytest.raises(ValueError, match="blackout"):
        pop_blackout_flag(args)


@pytest.mark.parametrize("camera", ["agentview", "wrist"])
def test_only_the_chosen_camera_is_black(camera: str) -> None:
    images = {key: torch.ones(1, 3, 4, 4) for key in CAMERAS.values()}
    result = blacken(lambda observation: observation, camera)(images)
    for name, key in CAMERAS.items():
        assert bool(result[key].any()) == (name != camera)
    assert images[CAMERAS[camera]].all()  # the original is not modified


def test_missing_camera_is_an_error() -> None:
    with pytest.raises(KeyError):
        blacken(lambda observation: observation, "wrist")({})
