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

If a run crashes, continue Run A from its last checkpoint with LeRobot's own resume. It restores
the optimizer, the learning-rate schedule and the position in the data order:
    lerobot-train --resume=true \
        --config_path=outputs/train/run_a/checkpoints/last/pretrained_model/train_config.json
"""

from __future__ import annotations

import argparse
import json
import logging
import shlex
import sys
from pathlib import Path

from vla_robust.config import EpisodeList, RunConfig, load_episode_list, load_run_config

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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", type=Path, required=True, help="run config, configs/runs/*.yaml")
    parser.add_argument("--dry-run", action="store_true", help="print the command, don't train")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args(argv)
    try:
        cfg = load_run_config(args.run)
        episode_list = load_episode_list(cfg.episodes_file, cfg)
    except (FileNotFoundError, ValueError) as err:
        logger.error("%s", err)
        return 1

    train_args = build_train_args(cfg, episode_list.episodes)
    log_run(cfg, episode_list)
    print(format_command(train_args), flush=True)
    if args.dry_run:
        return 0
    if cfg.output_dir.exists():
        # LeRobot refuses too, but only after a minute of imports.
        logger.error("%s already exists; move it away or rename the run", cfg.output_dir)
        return 1

    # Imported late so that --dry-run and the tests don't wait for PyTorch.
    from lerobot.scripts.lerobot_train import main as lerobot_train_main

    # LeRobot reads its flags from sys.argv, so present ours as if typed on the command line.
    sys.argv = ["lerobot-train", *train_args]
    lerobot_train_main()
    return 0


# This guard is required, not just style. LeRobot's data-loader workers start with "spawn": each
# one is a new Python process that imports this file again. Without the guard, every worker would
# try to launch its own training run.
if __name__ == "__main__":
    sys.exit(main())
