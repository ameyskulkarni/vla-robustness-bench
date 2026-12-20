"""Pick random failed camera episodes per run, as a CSV for you to label by hand.

Open each video, then write one of these into the `label` column:
    mislocalized   the gripper closes in the wrong place, near the bowl
    grasp_drop     right place, but the bowl slips or falls
    wrong_object   it goes for another object
    timeout        it hesitates or wanders until the step limit
    other          anything else (say what in `notes`)

Usage (in the vla env, from the repo root):
    python scripts/sample_failures.py --runs run_a run_b --n 15 --seed 0 \
        --out results/failure_labels.csv
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

from vla_robust.analysis.failures import sample_failures
from vla_robust.analysis.results import load_eval

logger = logging.getLogger("sample_failures")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--runs", nargs="+", required=True, help="run names, e.g. run_a run_b")
    parser.add_argument("--n", type=int, default=15, help="failures per run (default: 15)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True, help="output CSV path")
    parser.add_argument("--eval-root", type=Path, default=Path("outputs/eval"))
    parser.add_argument("--subset", type=Path, default=Path("configs/eval/camera_subset.json"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args(argv)
    if args.out.exists():
        # It may hold an hour of hand labelling.
        logger.error("%s already exists and may contain labels; move it away first", args.out)
        return 1
    subset = json.loads(args.subset.read_text(encoding="utf-8"))
    parts = []
    try:
        for run in args.runs:
            eval_dir = args.eval_root / run / "camera"
            parts.append(
                sample_failures(load_eval(eval_dir), subset, run, eval_dir, args.n, args.seed)
            )
    except (FileNotFoundError, ValueError) as err:
        logger.error("%s", err)
        return 1
    table = pd.concat(parts, ignore_index=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    logger.info("Wrote %d failures to %s; now fill in the label column", len(table), args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
