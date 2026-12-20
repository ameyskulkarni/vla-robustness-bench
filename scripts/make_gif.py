"""Make a side-by-side GIF of two models on the same camera-shifted variant.

Usage (in the vla env, from the repo root):
    # 1. List the variants that the left model failed and the right model solved
    python scripts/make_gif.py --left outputs/eval/run_a/camera --right outputs/eval/run_b/camera
    # 2. Pick one
    python scripts/make_gif.py --left outputs/eval/run_a/camera --right outputs/eval/run_b/camera \
        --task-id 700 --out results/figures/a_vs_b.gif
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from vla_robust.analysis.failures import video_path
from vla_robust.analysis.gif import make_small_gif, read_video
from vla_robust.analysis.results import load_eval
from vla_robust.eval.subsets import shift_kind

logger = logging.getLogger("make_gif")

# GitHub shows larger files slowly, and the pre-commit hook blocks files over 5 MB.
MAX_BYTES = 4_900_000


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--left", type=Path, required=True, help="camera eval folder, baseline")
    parser.add_argument("--right", type=Path, required=True, help="camera eval folder, augmented")
    parser.add_argument("--task-id", type=int, help="variant to show; without it, list candidates")
    parser.add_argument("--out", type=Path, help="output GIF path (needed with --task-id)")
    parser.add_argument("--names", nargs=2, default=["Baseline", "Augmented"])
    parser.add_argument("--subset", type=Path, default=Path("configs/eval/camera_subset.json"))
    args = parser.parse_args(argv)
    if args.task_id is not None and args.out is None:
        parser.error("--task-id needs --out")
    return args


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args(argv)
    try:
        solved = [
            load_eval(folder).set_index("task_id")["success"] for folder in (args.left, args.right)
        ]
        if args.task_id is None:
            variants = json.loads(args.subset.read_text(encoding="utf-8"))["variants"]
            for v in variants:
                i = v["lerobot_task_id"]
                if not solved[0].get(i, True) and solved[1].get(i, False):
                    print(f"{i}  level {v['difficulty']}  {shift_kind(v['name']):8} {v['name']}")
            return 0
        captions = []
        for name, success in zip(args.names, solved, strict=True):
            if args.task_id not in success.index:
                raise ValueError(f"task {args.task_id} was not evaluated by both models")
            captions.append(f"{name}: {'success' if success[args.task_id] else 'fail'}")
        videos = [
            read_video(video_path(folder, "libero_spatial", args.task_id))
            for folder in (args.left, args.right)
        ]
        data = make_small_gif(videos[0], videos[1], (captions[0], captions[1]), MAX_BYTES)
    except (FileNotFoundError, ValueError) as err:
        logger.error("%s", err)
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(data)
    logger.info("Wrote %s (%.1f MB)", args.out, len(data) / 1e6)
    return 0


if __name__ == "__main__":
    sys.exit(main())
