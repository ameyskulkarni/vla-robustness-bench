"""Write the list of training episodes that belong to one LIBERO suite.

The output is committed to git, so every run trains on exactly the same demonstrations and
anyone can see which ones. The dataset and its revision come from a run config, which keeps one
source of truth: the episode list always describes the dataset that the run trains on.

Usage (in the vla env, where `libero` is the original LIBERO):
    python scripts/select_episodes.py --suite libero_spatial \
        --out configs/data/spatial_episodes.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from vla_robust.config import load_run_config
from vla_robust.data.episodes import read_task_tables, select_episodes, suite_task_names

logger = logging.getLogger("select_episodes")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--suite", required=True, help="LIBERO suite, e.g. libero_spatial")
    parser.add_argument("--out", type=Path, required=True, help="output JSON path")
    parser.add_argument(
        "--run",
        type=Path,
        default=Path("configs/runs/run_a_baseline.yaml"),
        help="run config that names the dataset and its revision (default: %(default)s)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args(argv)
    try:
        cfg = load_run_config(args.run)
        task_names = suite_task_names(args.suite)
        task_index, frames = read_task_tables(cfg.dataset_repo_id, cfg.dataset_revision)
        selection = select_episodes(task_index, frames, task_names)
    except (OSError, ValueError) as err:
        logger.error("%s", err)
        return 1

    record = {
        "suite": args.suite,
        "dataset_repo_id": cfg.dataset_repo_id,
        "dataset_revision": cfg.dataset_revision,
        "n_episodes": len(selection.episodes),
        "n_frames": selection.n_frames,
        "episodes_per_task": selection.episodes_per_task,
        "episodes": selection.episodes,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

    for name, count in selection.episodes_per_task.items():
        logger.info("%3d episodes  %s", count, name)
    logger.info(
        "Selected %d of %d episodes (%d frames)",
        len(selection.episodes),
        frames["episode_index"].nunique(),
        selection.n_frames,
    )
    logger.info("Wrote %s", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
