"""Compare two evaluations of the same episodes: success of each, and a paired test.

Usage (in the vla env, from the repo root):
    python scripts/compare_evals.py outputs/eval/run_a/camera outputs/eval/run_b/camera
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from vla_robust.analysis.results import compare_paired, load_eval

logger = logging.getLogger("compare_evals")


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("first", type=Path, help="folder with eval_info.json")
    parser.add_argument("second", type=Path, help="folder with eval_info.json, same episodes")
    args = parser.parse_args(argv)
    try:
        first, second = load_eval(args.first), load_eval(args.second)
        result = compare_paired(first, second)
    except (FileNotFoundError, ValueError) as err:
        logger.error("%s", err)
        return 1
    for path, table in ((args.first, first), (args.second, second)):
        solved = int(table["success"].sum())
        print(f"{100 * solved / len(table):5.1f}%  {solved:>3} of {len(table)}  {path}")
    print(
        f"difference {100 * result.gain:+.1f} points | solved only by the first: "
        f"{result.only_first}, only by the second: {result.only_second} | "
        f"McNemar p = {result.p_value:.2g}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
