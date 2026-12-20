"""Draw the results figure from the summary table.

Usage (in the vla env, from the repo root):
    python scripts/plot_results.py --summary results/summary.csv \
        --out results/figures/camera_success.png --title "State your finding here"
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from vla_robust.analysis.plots import plot_success

logger = logging.getLogger("plot_results")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--summary", type=Path, required=True, help="CSV from summarize.py")
    parser.add_argument("--out", type=Path, required=True, help="output PNG path")
    parser.add_argument(
        "--title",
        default="Success on clean and camera-shifted LIBERO-Spatial",
        help="once you know the result, state it here",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args(argv)
    if not args.summary.is_file():
        logger.error("%s not found; run scripts/summarize.py first", args.summary)
        return 1
    figure = plot_success(pd.read_csv(args.summary), args.title)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.out, dpi=160, facecolor="white")
    logger.info("Wrote %s", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
