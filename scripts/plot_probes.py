"""Draw the figure of the follow-up tests (scripts/probe.sh and scripts/run_c.sh).

Runs without results are left out, so the figure can be drawn before Run C has finished.

Usage (in the vla env, from the repo root):
    python scripts/plot_probes.py --out results/figures/probe_success.png
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from vla_robust.analysis.plots import plot_probes
from vla_robust.analysis.results import load_eval
from vla_robust.analysis.stats import wilson_interval

logger = logging.getLogger("plot_probes")

PROBES = ("black_agentview", "black_wrist", "light", "textures", "layout", "robot_start")


def collect(runs: list[str], eval_root: Path, probe_root: Path) -> pd.DataFrame:
    """One row per run and test that has finished: n, success rate and its 95% interval."""
    folders = [("camera", "overall", eval_root / "{run}" / "camera")]
    folders += [("probe", name, probe_root / "{run}" / name) for name in PROBES]
    rows = []
    for run in runs:
        for bench, group, pattern in folders:
            folder = Path(str(pattern).format(run=run))
            if not (folder / "eval_info.json").is_file():
                continue
            success = load_eval(folder)["success"]
            n, k = len(success), int(success.sum())
            low, high = wilson_interval(k, n)
            rows.append(
                {"run": run, "bench": bench, "group": group, "n": n, "success_rate": k / n}
                | {"ci_low": low, "ci_high": high}
            )
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True, help="output PNG path")
    parser.add_argument("--runs", nargs="+", default=["run_a", "run_b", "run_c"])
    parser.add_argument("--eval-root", type=Path, default=Path("outputs/eval"))
    parser.add_argument("--probe-root", type=Path, default=Path("outputs/probe"))
    parser.add_argument("--title", default="Which camera each model relies on, and other changes")
    args = parser.parse_args(argv)

    table = collect(args.runs, args.eval_root, args.probe_root)
    if table.empty:
        logger.error("no finished evaluations of %s found", args.runs)
        return 1
    missing = [run for run in args.runs if run not in set(table["run"])]
    if missing:
        logger.info("no results yet for %s; left out", missing)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    plot_probes(table, args.title).savefig(args.out, dpi=150)
    logger.info("Wrote %s", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
