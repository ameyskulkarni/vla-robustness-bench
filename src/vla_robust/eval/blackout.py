"""Hide one camera from the policy during an evaluation, to find out whether it needs that camera.

Run B trained with the agentview black in 15% of its samples, so its camera robustness could have
two causes: it copes with a shifted agentview, or it relies on the wrist camera instead. Evaluating
with one camera black helps to tell them apart.

Only the policy's input changes. The simulator, the goal check and the saved videos do not, so the
videos still show the full scene.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

# Short name -> the simulator's camera key (before the rename map)
CAMERAS = {"agentview": "observation.images.image", "wrist": "observation.images.image2"}


def pop_blackout_flag(argv: list[str]) -> tuple[str | None, list[str]]:
    """Take ``--blackout=<camera>`` out of the arguments, because LeRobot doesn't know the flag.

    Returns:
        The camera's short name, or None without the flag, and the remaining arguments.

    Raises:
        ValueError: If the camera is unknown or the flag is malformed or repeated.
    """
    ours = [arg for arg in argv if arg.startswith("--blackout")]
    if not ours:
        return None, argv
    flag, _, camera = ours[0].partition("=")
    if len(ours) > 1 or flag != "--blackout" or camera not in CAMERAS:
        raise ValueError(f"use --blackout=agentview or --blackout=wrist once, got {ours}")
    return camera, [arg for arg in argv if arg not in ours]


def blacken(prepare: Callable[..., dict[str, Any]], camera: str) -> Callable[..., dict[str, Any]]:
    """Wrap LeRobot's observation step so that ``camera`` is always black (all zeros)."""
    key = CAMERAS[camera]

    def prepare_and_blacken(*args: Any, **kwargs: Any) -> dict[str, Any]:
        observation = prepare(*args, **kwargs)
        # A missing key raises KeyError: better than an evaluation that hides nothing.
        return {**observation, key: torch.zeros_like(observation[key])}

    return prepare_and_blacken


def install_blackout(camera: str) -> None:
    """Make `lerobot-eval` hide ``camera`` from the policy, in this process."""
    from lerobot.scripts import lerobot_eval

    # LeRobot picks one of these two, depending on the simulator.
    for name in ("prepare_canonical_observation", "preprocess_observation"):
        setattr(lerobot_eval, name, blacken(getattr(lerobot_eval, name), camera))
