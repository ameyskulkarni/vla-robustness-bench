"""Hide part of a camera image during an evaluation, with a square that stays in place.

The camera blackout (blackout.py) hides a whole camera. Here only a square is hidden, like an
object standing between the camera and the table. Six fixed conditions, listed in CONDITIONS:

    target_small/medium/large   gray square over the bowl to pick up, 3 sizes  (scene camera)
    random_medium               gray square at a random place                  (scene camera)
    mosaic_medium               colored mosaic over the bowl                    (scene camera)
    wrist_medium                gray square at a random place                  (wrist camera)

Design choices, each for a reason:
  - The square is placed once per episode, after the scene has settled, and then stays put. A
    real obstacle doesn't follow the bowl; a square that did would tell the policy where it is.
  - "On the target" uses the simulator: the bowl's 3D position is projected into the image with
    the camera's parameters. In all 10 LIBERO-Spatial tasks the bowl to pick up is
    ``akita_black_bowl_1`` (each task's BDDL file names it first under ``obj_of_interest``).
  - Random choices (place, mosaic colors) come from a generator seeded by the task and the start
    state, never by the model. Every model therefore meets the same square in the same episode, and
    the clean evaluation is the same episode without a square: all comparisons are paired.
  - Training (Run D) uses flat single-color rectangles. The mosaic is a look the policy never saw
    in training, to check whether robustness carries over to an unfamiliar occluder.

Unlike the blackout, the square is drawn inside the simulator process, where the object positions
are known. The saved videos show the scene camera as the policy sees it, square included.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

Camera = Literal["agentview", "wrist"]
Place = Literal["target", "random"]
Look = Literal["gray", "mosaic"]

# The object to cover, and each camera: (name in the simulator, image key in LeRobot's LiberoEnv)
TARGET_OBJECT = "akita_black_bowl_1"
_CAMERAS: dict[Camera, tuple[str, str]] = {
    "agentview": ("agentview", "image"),
    "wrist": ("robot0_eye_in_hand", "image2"),
}
GRAY = 128
MOSAIC_BLOCK = 0.025  # mosaic tile side, as a fraction of the image side (9 px at 360 px)
SEED = 20261222  # base of every per-episode random generator; never change it between models

# Environment variables that carry the condition into LeRobot's simulator processes
CONDITION_VARIABLE = "VLA_OCCLUSION"
LOG_VARIABLE = "VLA_OCCLUSION_LOG"


@dataclass(frozen=True)
class Occluder:
    """One occlusion condition.

    Attributes:
        camera: Which camera image gets the square.
        place: "target" centers it on the bowl to pick up; "random" anywhere in the image.
        side: Side of the square as a fraction of the image side. 0.25 hides 6.25% of the image.
        look: "gray" is flat mid-gray; "mosaic" is random colored tiles.
    """

    camera: Camera
    place: Place
    side: float
    look: Look

    def __post_init__(self) -> None:
        if self.camera not in _CAMERAS:
            raise ValueError(f"camera must be one of {sorted(_CAMERAS)}, got {self.camera!r}")
        if self.place not in ("target", "random"):
            raise ValueError(f"place must be 'target' or 'random', got {self.place!r}")
        if self.look not in ("gray", "mosaic"):
            raise ValueError(f"look must be 'gray' or 'mosaic', got {self.look!r}")
        if not 0.0 < self.side <= 1.0:
            raise ValueError(f"side must be in (0, 1], got {self.side}")


# Sizes. Measured on the start frames of all 10 tasks (bowl pixels found by rendering the scene with
# and without the bowl): the small square hides 62-96% of the bowl (83% on average), the medium and
# large ones hide all of it. The bowl is about 35-50 px wide in the 360 px image.
CONDITIONS: dict[str, Occluder] = {
    "target_small": Occluder("agentview", "target", 0.15, "gray"),
    "target_medium": Occluder("agentview", "target", 0.25, "gray"),
    "target_large": Occluder("agentview", "target", 0.35, "gray"),
    "random_medium": Occluder("agentview", "random", 0.25, "gray"),
    "mosaic_medium": Occluder("agentview", "target", 0.25, "mosaic"),
    "wrist_medium": Occluder("wrist", "random", 0.25, "gray"),
}

Box = tuple[int, int, int, int]  # top, bottom, left, right: image[top:bottom, left:right]


def episode_rng(task_id: int, start_state: int) -> np.random.Generator:
    """The random generator of one episode: the same for every model and every condition."""
    return np.random.default_rng([SEED, task_id, start_state])


def side_pixels(occluder: Occluder, height: int, width: int) -> int:
    """Side of the square in pixels, at least 1."""
    return max(1, round(occluder.side * min(height, width)))


def box_around(center: tuple[float, float], side: int, height: int, width: int) -> Box:
    """A ``side`` x ``side`` square centered on ``center`` (row, column), moved inside the image.

    Moving it keeps the hidden area the same size when the target is near an edge.
    """
    top = int(round(center[0] - side / 2))
    left = int(round(center[1] - side / 2))
    top = min(max(top, 0), height - side)
    left = min(max(left, 0), width - side)
    return top, top + side, left, left + side


def random_box(rng: np.random.Generator, side: int, height: int, width: int) -> Box:
    """A ``side`` x ``side`` square at a uniformly random place, entirely inside the image."""
    top = int(rng.integers(0, height - side + 1))
    left = int(rng.integers(0, width - side + 1))
    return top, top + side, left, left + side


def make_patch(look: Look, side: int, image_side: int, rng: np.random.Generator) -> np.ndarray:
    """The square's pixels: ``(side, side, 3)`` uint8."""
    if look == "gray":
        return np.full((side, side, 3), GRAY, dtype=np.uint8)
    tile = max(1, round(MOSAIC_BLOCK * image_side))
    tiles = -(-side // tile)  # ceiling division
    colors = rng.integers(0, 256, size=(tiles, tiles, 3), dtype=np.uint8)
    return np.repeat(np.repeat(colors, tile, axis=0), tile, axis=1)[:side, :side]


def paint(image: np.ndarray, box: Box, patch: np.ndarray) -> np.ndarray:
    """A copy of ``image`` (H, W, 3) with ``patch`` drawn into ``box``; the input is unchanged."""
    top, bottom, left, right = box
    painted = image.copy()
    painted[top:bottom, left:right] = patch
    return painted


def project(
    camera_position: np.ndarray,
    camera_rotation: np.ndarray,
    fovy_degrees: float,
    point: np.ndarray,
    height: int,
    width: int,
) -> tuple[float, float]:
    """Where a 3D world point appears in an upright camera image, as (row, column) in pixels.

    A pinhole camera. MuJoCo's camera looks along its own -z axis, with +y pointing up in the
    image and +x to the right. The vertical field of view ``fovy`` sets the focal length.

    Args:
        camera_position: (3,) camera position in the world.
        camera_rotation: (3, 3) rotation whose columns are the camera's x, y, z axes in the world.
        fovy_degrees: Vertical field of view.
        point: (3,) world point.
        height: Image height in pixels.
        width: Image width in pixels.
    """
    x, y, z = camera_rotation.T @ (point - camera_position)  # the point in camera coordinates
    depth = -z  # distance in front of the camera
    focal = 0.5 * height / np.tan(np.deg2rad(fovy_degrees) / 2)
    return height / 2 - focal * y / depth, width / 2 + focal * x / depth


def target_center(env: Any, camera: str, height: int, width: int) -> tuple[float, float]:
    """Where the target bowl's center appears in the raw simulator image, as (row, column).

    ``env`` is LIBERO's OffScreenRenderEnv. The raw images it returns (and LeRobot's LiberoEnv
    passes on) are upside down, the OpenGL convention, so the upright row is mirrored. LeRobot
    later turns them by 180 degrees for the policy. Checked on the start frames of all 10 tasks:
    a square of 25% side centered here hides every pixel of the bowl.
    """
    sim = env.sim
    camera_id = sim.model.camera_name2id(camera)
    body = sim.model.body_name2id(env.env.objects_dict[TARGET_OBJECT].root_body)
    row, column = project(
        np.asarray(sim.data.cam_xpos[camera_id]),
        np.asarray(sim.data.cam_xmat[camera_id]).reshape(3, 3),
        float(sim.model.cam_fovy[camera_id]),
        np.asarray(sim.data.body_xpos[body]),
        height,
        width,
    )
    return height - 1 - row, column


def install_occlusion(name: str, log_path: Path | None = None) -> None:
    """Make LeRobot's LIBERO environment draw condition ``name``'s square, in this process.

    At every reset the square is placed for the new episode and remembered; every observation of
    that episode then gets it. ``log_path`` receives one JSON line per episode with the square's
    place, so the analysis can check that every episode was occluded.

    Raises:
        ValueError: If ``name`` is not one of CONDITIONS.
    """
    if name not in CONDITIONS:
        raise ValueError(f"unknown occlusion condition {name!r}; choose from {sorted(CONDITIONS)}")
    occluder = CONDITIONS[name]
    sim_camera, image_key = _CAMERAS[occluder.camera]

    from lerobot.sim.integrations.libero import LiberoEnv

    original_reset = LiberoEnv.reset
    original_format = LiberoEnv._format_raw_obs

    def occlude(
        observation: dict[str, Any], square: tuple[Box, np.ndarray] | None
    ) -> dict[str, Any]:
        if square is None:
            return observation
        pixels = dict(observation["pixels"])
        # A missing key raises KeyError: better than an evaluation that hides nothing.
        pixels[image_key] = paint(pixels[image_key], *square)
        return {**observation, "pixels": pixels}

    def format_raw_obs(self: Any, raw_obs: Any) -> Any:
        return occlude(original_format(self, raw_obs), getattr(self, "_vla_square", None))

    def reset(self: Any, seed: Any = None, **kwargs: Any) -> Any:
        self._vla_square = None  # no square while the scene settles
        start_state = self.init_state_id
        if self._init_states is not None:
            start_state %= len(self._init_states)
        observation, info = original_reset(self, seed=seed, **kwargs)

        height, width = self.observation_height, self.observation_width
        side = side_pixels(occluder, height, width)
        rng = episode_rng(self.task_id, start_state)
        if occluder.place == "target":
            center = target_center(self._env, sim_camera, height, width)
            box = box_around(center, side, height, width)
        else:
            center = None
            box = random_box(rng, side, height, width)
        self._vla_square = (box, make_patch(occluder.look, side, min(height, width), rng))

        if log_path is not None:
            record = {"condition": name, "task_id": self.task_id, "start_state": start_state}
            record |= {"box": list(box), "target_center": center, **asdict(occluder)}
            with log_path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(record) + "\n")
        return occlude(observation, self._vla_square), info

    LiberoEnv.reset = reset
    LiberoEnv._format_raw_obs = format_raw_obs


def install_occlusion_from_environment() -> str | None:
    """Install the condition named in ``$VLA_OCCLUSION``, if set. Returns its name or None.

    LeRobot runs each simulator in a process of its own, which can't see our command-line flags
    but inherits environment variables.
    """
    name = os.environ.get(CONDITION_VARIABLE)
    if not name:
        return None
    log = os.environ.get(LOG_VARIABLE)
    install_occlusion(name, Path(log) if log else None)
    return name


def pop_occlusion_flag(argv: list[str]) -> tuple[str | None, list[str]]:
    """Take ``--occlusion=<condition>`` out of the arguments, because LeRobot doesn't know it.

    Raises:
        ValueError: If the condition is unknown or the flag is malformed or repeated.
    """
    ours = [arg for arg in argv if arg.startswith("--occlusion")]
    if not ours:
        return None, argv
    flag, _, name = ours[0].partition("=")
    if len(ours) > 1 or flag != "--occlusion" or name not in CONDITIONS:
        raise ValueError(f"use --occlusion=<one of {sorted(CONDITIONS)}> once, got {ours}")
    return name, [arg for arg in argv if arg not in ours]
