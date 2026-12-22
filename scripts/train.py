"""Launch one training run from its YAML config.

This is a thin layer over `lerobot-train`. It turns a run config into command-line flags and
calls LeRobot's own entry point in this process. LeRobot does all the training.

Why not type the `lerobot-train` command by hand?
  - The config is in git, so what ran is on record, and two runs can be compared with `diff`.
  - Settings that no run may change are fixed below, in one place.
Why in this process and not as a subprocess?
  - Phase 5 replaces one LeRobot function (the dataset factory) to add the augmentation. That
    only works in the same Python process.

Usage (in the vla env, from the repo root):
    python scripts/train.py --run configs/runs/run_a_baseline.yaml --dry-run   # only print
    python scripts/train.py --run configs/runs/run_a_baseline.yaml             # train

If a run crashes, add --resume to continue from its last checkpoint. LeRobot restores the weights,
the optimizer, the learning-rate schedule and the position in the data order. Always resume through
this script: plain `lerobot-train --resume` knows nothing about the augmentation and would silently
finish Run B without it.
    python scripts/train.py --run configs/runs/run_b_augment.yaml --resume
"""

from __future__ import annotations

import argparse
import json
import logging
import shlex
import sys
from pathlib import Path
from typing import Any

from vla_robust.config import (
    AugmentConfig,
    EpisodeList,
    RunConfig,
    load_episode_list,
    load_run_config,
)

logger = logging.getLogger("train")

# LIBERO's camera names -> the names SmolVLA was pretrained with. Must match scripts/eval.sh.
RENAME_MAP = {
    "observation.images.image": "observation.images.camera1",  # agentview (third person)
    "observation.images.image2": "observation.images.camera2",  # wrist
}


def build_train_args(cfg: RunConfig, episodes: list[int]) -> list[str]:
    """Translate a run config into `lerobot-train` flags."""
    return [
        # --- model: start from pretrained SmolVLA. Its own config freezes the vision-language
        #     model and trains only the action expert and the projection layers.
        f"--policy.path={cfg.policy_path}",
        f"--policy.pretrained_revision={cfg.policy_revision}",
        "--policy.device=cuda",
        "--policy.push_to_hub=false",  # keep checkpoints on this machine
        # smolvla_base declares the robot it was pretrained on: a 6-dim state and 3 cameras. LIBERO
        # has an 8-dim state and 2 cameras. null means "take the inputs from the dataset". Without
        # it training still runs, but lerobot-eval rejects every checkpoint (shape mismatch).
        "--policy.input_features=null",
        # --- data: the suite's episodes only
        f"--dataset.repo_id={cfg.dataset_repo_id}",
        f"--dataset.revision={cfg.dataset_revision}",
        f"--dataset.episodes={json.dumps(episodes, separators=(',', ':'))}",
        f"--rename_map={json.dumps(RENAME_MAP)}",
        # --- optimization
        f"--seed={cfg.seed}",
        f"--steps={cfg.steps}",
        f"--batch_size={cfg.batch_size}",
        # fp32 weights, bf16 math. Never --policy.dtype=bfloat16: bf16 *weights* keep about 3
        # significant digits, so most small optimizer updates would round away to nothing.
        "--accelerator.mixed_precision=bf16",
        # --- output
        f"--output_dir={cfg.output_dir}",
        f"--job_name={cfg.name}",
        f"--save_freq={cfg.save_freq}",
        f"--log_freq={cfg.log_freq}",
        "--trackio.enable=false",  # the tracker can upload to the Hub; the log file is enough
    ]


def build_resume_args(cfg: RunConfig) -> list[str]:
    """Flags that continue a run. All settings come from the checkpoint's own train_config.json."""
    config = cfg.output_dir / "checkpoints" / "last" / "pretrained_model" / "train_config.json"
    if not config.is_file():
        raise FileNotFoundError(f"nothing to resume: {config} not found")
    return ["--resume=true", f"--config_path={config}"]


def install_augmentation_hook(augment: AugmentConfig) -> None:
    """Make LeRobot train on augmented images, without changing LeRobot's code.

    `lerobot_train.train()` calls `make_train_eval_datasets(cfg)` to create its datasets. Python
    looks that name up in the `lerobot_train` module each time it is called, so replacing it there
    makes LeRobot call our version, which wraps the training dataset and changes nothing else.

    It must be replaced in `lerobot_train`, where it is used, and not in `lerobot.datasets`, where
    it is defined: `from lerobot.datasets import ...` already gave `lerobot_train` its own copy of
    the name.
    """
    from lerobot.scripts import lerobot_train

    from vla_robust.augment.wrapper import AgentviewAugmentedDataset

    # If LeRobot renames the function, stop here instead of training without augmentation.
    original = getattr(lerobot_train, "make_train_eval_datasets", None)
    if original is None:
        raise RuntimeError("lerobot_train.make_train_eval_datasets is gone; update this hook")

    def make_augmented_datasets(train_cfg: Any) -> tuple[Any, Any]:
        if train_cfg.dataset.image_transforms.enable:
            raise ValueError("LeRobot's image_transforms are on; images would be augmented twice")
        train_dataset, eval_dataset = original(train_cfg)
        logging.info("Augmentation hook active: %s", augment)
        return AgentviewAugmentedDataset(train_dataset, augment), eval_dataset

    lerobot_train.make_train_eval_datasets = make_augmented_datasets


def format_command(args: list[str]) -> str:
    """Format the command for reading: one flag per line, with the episode list shortened."""
    lines = ["lerobot-train"]
    for arg in args:
        flag, _, value = arg.partition("=")
        if flag == "--dataset.episodes":
            episodes = json.loads(value)
            lines.append(f"{flag}=[{episodes[0]},...,{episodes[-1]}]  # {len(episodes)} episodes")
        else:
            lines.append(shlex.quote(arg))
    return "\n    ".join(lines)


def log_run(cfg: RunConfig, episode_list: EpisodeList) -> None:
    logger.info("Config: %s", cfg)
    logger.info(
        "Data: %d episodes, %d frames. %d steps x batch %d = %.1f epochs",
        len(episode_list.episodes),
        episode_list.n_frames,
        cfg.steps,
        cfg.batch_size,
        episode_list.epochs(cfg.steps, cfg.batch_size),
    )
    # Not a lerobot-train flag, so the printed command can't show it.
    augmented = cfg.augment is not None and cfg.augment.enabled
    if not augmented:
        logger.info("Augmentation: off")
    else:
        assert cfg.augment is not None
        logger.info(
            "Augmentation: on. Agentview changed; hidden in %.0f%% of samples, wrist in %.0f%%; "
            "part of a camera covered in %.0f%%",
            100 * cfg.augment.view_dropout_p,
            100 * cfg.augment.wrist_dropout_p,
            100 * cfg.augment.occlusion_p,
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", type=Path, required=True, help="run config, configs/runs/*.yaml")
    parser.add_argument("--dry-run", action="store_true", help="print the command, don't train")
    parser.add_argument("--resume", action="store_true", help="continue from the last checkpoint")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args(argv)
    try:
        cfg = load_run_config(args.run)
        episode_list = load_episode_list(cfg.episodes_file, cfg)
        if args.resume:
            train_args = build_resume_args(cfg)
        else:
            train_args = build_train_args(cfg, episode_list.episodes)
    except (FileNotFoundError, ValueError) as err:
        logger.error("%s", err)
        return 1

    log_run(cfg, episode_list)
    print(format_command(train_args), flush=True)
    if args.dry_run:
        return 0
    if cfg.output_dir.exists() and not args.resume:
        # LeRobot refuses too, but only after its slow imports.
        logger.error("%s already exists; pass --resume or move it away", cfg.output_dir)
        return 1

    # Imported late so that --dry-run and the tests don't wait for PyTorch.
    from lerobot.scripts.lerobot_train import main as lerobot_train_main

    if cfg.augment is not None:
        install_augmentation_hook(cfg.augment)

    # LeRobot reads its flags from sys.argv, so present ours as if typed on the command line.
    sys.argv = ["lerobot-train", *train_args]
    lerobot_train_main()
    return 0


# This guard is required, not just style. LeRobot's data-loader workers start with "spawn": each
# one is a new Python process that imports this file again. Without the guard, every worker would
# try to launch its own training run.
if __name__ == "__main__":
    sys.exit(main())
