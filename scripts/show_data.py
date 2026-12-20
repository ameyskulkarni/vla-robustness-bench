"""Look at the data: print its values and save a picture. Explained in docs/VLA Codebase Guide.md.

A LIBERO demonstration is a recording: images, robot states and expert actions (env `vla`):
    python scripts/show_data.py libero --episode 1261

A LIBERO-Plus variant is not a recording but a scene to simulate (env `vla-plus`):
    python scripts/show_data.py libero-plus                        # one example per category
    python scripts/show_data.py libero-plus --task-ids 608 613     # these variants

Pictures go to outputs/data_samples/ unless you pass --out.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import textwrap
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # draw to a file, no window needed
import matplotlib.pyplot as plt
import numpy as np

from vla_robust.eval.subsets import load_classification

CAMERAS = {"observation.images.image": "agentview", "observation.images.image2": "wrist"}
REPO_ID = "lerobot/libero"
REVISION = "a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4"  # same as configs/runs/*.yaml
COLORS = ["#257de0", "#f47230", "#00b894"]
TASK_ENDING = "_and_place_it_on_the_plate"  # every LIBERO-Spatial task name ends like this
# One example of every LIBERO-Plus category, all from the same original task. Sensor-noise variants
# with noise 1-10 (motion blur) or 31-40 (fog) crash: they use functions that NumPy 2 removed.
EXAMPLE_IDS = [613, 2148, 20, 1402, 1767, 285, 984]
SETTLE_STEPS = 10  # LeRobot also waits 10 steps, so that objects come to rest


def show_libero(episode: int, n_frames: int, out: Path) -> None:
    """Print and draw ``n_frames`` evenly spaced frames of one demonstration."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    dataset = LeRobotDataset(REPO_ID, revision=REVISION, episodes=[episode])
    picks = np.linspace(0, len(dataset) - 1, n_frames).round().astype(int)
    samples = [dataset[int(i)] for i in picks]
    actions = np.stack(dataset.hf_dataset["action"])

    print(f"Episode {episode}: {len(dataset)} frames. Task: {samples[0]['task']!r}\n")
    np.set_printoptions(precision=2, suppress=True, floatmode="fixed")
    for i, sample in zip(picks, samples, strict=True):
        print(f"frame {i:3d}  state  {sample['observation.state'].numpy()}")
        print(f"           action {sample['action'].numpy()}")

    figure = plt.figure(figsize=(2 * n_frames, 6.6), layout="constrained")
    images, curves = figure.subfigures(2, 1, height_ratios=[2, 1.2])
    figure.suptitle(f"Episode {episode}: {samples[0]['task']}")
    axes = images.subplots(len(CAMERAS), n_frames)
    for row, (key, camera) in enumerate(CAMERAS.items()):
        for column, (i, sample) in enumerate(zip(picks, samples, strict=True)):
            axis = axes[row, column]
            axis.imshow(sample[key].permute(1, 2, 0))  # (3, H, W) -> (H, W, 3)
            axis.set(xticks=[], yticks=[])
            if row == 0:
                axis.set_title(f"frame {i}", fontsize=9)
        axes[row, 0].set_ylabel(camera)

    groups = [("move", ["x", "y", "z"]), ("rotate", ["rx", "ry", "rz"]), ("gripper", ["gripper"])]
    start = 0
    for axis, (title, names) in zip(curves.subplots(1, 3), groups, strict=True):
        for j, name in enumerate(names):
            axis.plot(actions[:, start + j], color=COLORS[j], linewidth=1.5, label=name)
        start += len(names)
        axis.set_title(f"action: {title}", fontsize=9)
        axis.set_xlabel("frame", fontsize=8)
        axis.spines[["top", "right"]].set_visible(False)
        if len(names) > 1:
            axis.legend(frameon=False, fontsize=8, ncols=3)
    axis.set_yticks([-1, 1], ["open", "close"])
    save(figure, out)


def first_image(bddl_file: Path, init_state: np.ndarray) -> np.ndarray:
    """Start one scene in the simulator and return the agentview image the policy would see."""
    from libero.libero.envs import OffScreenRenderEnv

    env = OffScreenRenderEnv(bddl_file_name=str(bddl_file), camera_heights=256, camera_widths=256)
    try:
        env.seed(0)
        env.reset()
        env.set_init_state(init_state)
        for _ in range(SETTLE_STEPS):
            observation, *_ = env.step([0, 0, 0, 0, 0, 0, -1])  # do nothing, gripper open
    finally:
        env.close()
    return np.asarray(observation["agentview_image"])[::-1, ::-1]  # rendered upside down


def show_libero_plus(task_ids: list[int], out: Path) -> None:
    """Print and draw LIBERO-Spatial variants of LIBERO-Plus next to the unchanged scene."""
    import torch
    from lerobot.sim.integrations.libero import get_task_init_states
    from libero.libero import benchmark, get_libero_path

    root = Path(get_libero_path("benchmark_root"))
    variants = load_classification(root / "benchmark" / "task_classification.json")[
        "libero_spatial"
    ]
    with contextlib.redirect_stdout(io.StringIO()):  # it prints all 2,402 task numbers
        suite: Any = benchmark.get_benchmark_dict()["libero_spatial"]()
    bddl_root = Path(get_libero_path("bddl_files")) / "libero_spatial"

    base = variants[task_ids[0]].name.split(TASK_ENDING)[0] + TASK_ENDING
    base_init = Path(get_libero_path("init_states")) / "libero_spatial" / f"{base}.pruned_init"
    start_state = torch.load(base_init, weights_only=False)[0]
    tiles = [("Original scene\n\n", first_image(bddl_root / f"{base}.bddl", start_state))]
    for task_id in task_ids:
        variant, task = variants[task_id], suite.get_task(task_id)
        states = get_task_init_states(suite, task_id, is_libero_plus=True)
        print(f"task id {task_id}: {variant.category}, difficulty level {variant.difficulty}")
        print(f"  name         {variant.name}")
        print(f"  instruction  {task.language}")
        print(f"  start states {states.shape} (number of states, numbers per state)\n")
        # The part of the name after the original task's name says what was changed.
        change = variant.name.split(TASK_ENDING)[1].lstrip("_")
        caption = f"{task_id}: {variant.category} (level {variant.difficulty})\n{change}"
        tiles.append((caption, first_image(bddl_root / task.bddl_file, states[0])))

    columns = min(4, len(tiles))
    rows = -(-len(tiles) // columns)
    figure, axes = plt.subplots(
        rows, columns, figsize=(2.9 * columns, 3.4 * rows), layout="constrained", squeeze=False
    )
    for axis in axes.flat:
        axis.axis("off")
    for axis, (caption, image) in zip(axes.flat, tiles, strict=False):
        axis.imshow(image)
        lines = [textwrap.fill(line, 38) for line in caption.split("\n")]
        axis.set_title("\n".join(lines), fontsize=8)
    save(figure, out)


def save(figure: Any, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out, dpi=110)
    print(f"\nSaved {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="source", required=True)
    libero = commands.add_parser("libero", help="one recorded demonstration")
    libero.add_argument("--episode", type=int, default=1261, help="Spatial: 1261 to 1692")
    libero.add_argument("--frames", type=int, default=6)
    libero.add_argument("--out", type=Path)
    plus = commands.add_parser("libero-plus", help="start images of simulated variants")
    plus.add_argument("--task-ids", type=int, nargs="+", default=EXAMPLE_IDS, help="0 to 2401")
    plus.add_argument("--out", type=Path)
    args = parser.parse_args()

    folder = Path("outputs/data_samples")
    if args.source == "libero":
        out = args.out or folder / f"libero_{args.episode}.png"
        show_libero(args.episode, args.frames, out)
    else:
        show_libero_plus(args.task_ids, args.out or folder / "libero_plus.png")


if __name__ == "__main__":
    main()
