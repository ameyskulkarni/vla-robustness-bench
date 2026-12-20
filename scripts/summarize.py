"""Summarize evaluation runs into one CSV: success and 95% Wilson interval per bench and level.

Reads outputs/eval/<run>/{clean,camera}/eval_info.json, as written by scripts/eval.sh, and
checks before writing anything that
  - every benchmark task was evaluated (no partial run slips into a results table), and
  - our overall Wilson interval equals the `pc_success_ci95` LeRobot computed itself, and
  - all camera runs got the same kind of instructions (with or without LIBERO-Plus's view code).

Usage (in the vla env, from the repo root):
    python scripts/summarize.py --runs public run_a run_b --out results/summary.csv \
        --headline results/headline.md --compare run_a run_b
    python scripts/summarize.py --failures results/failure_labels.csv   # count your labels
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from vla_robust.analysis.failures import count_labels
from vla_robust.analysis.plots import STYLES
from vla_robust.analysis.results import (
    compare_paired,
    headline_markdown,
    load_eval,
    missing_task_ids,
    read_reported_overall,
    summarize,
)
from vla_robust.eval.instructions import count_view_codes

logger = logging.getLogger("summarize")

BENCHES = ("clean", "camera")
CLEAN_TASK_IDS = set(range(10))  # LIBERO-Spatial's 10 tasks; must match scripts/eval.sh


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--runs", nargs="+", help="run names, e.g. public run_a run_b")
    parser.add_argument("--out", type=Path, help="output CSV path")
    parser.add_argument("--headline", type=Path, help="also write the README table (Markdown)")
    parser.add_argument(
        "--compare", nargs=2, metavar=("A", "B"), help="paired test of two runs, per bench"
    )
    parser.add_argument("--failures", type=Path, help="only count the labels in this CSV")
    parser.add_argument("--eval-root", type=Path, default=Path("outputs/eval"))
    parser.add_argument("--subset", type=Path, default=Path("configs/eval/camera_subset.json"))
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="summarize --limit runs, skip missing benches (a quick look; never for results/)",
    )
    args = parser.parse_args(argv)
    if args.failures is None and not (args.runs and args.out):
        parser.error("pass --runs and --out, or --failures")
    return args


def check_same_instructions(eval_root: Path, runs: list[str]) -> None:
    """Raise if some camera runs were scored with the view code in the text and others without.

    The code alone changes success a lot, so such a table would compare instructions, not models.
    """
    dirs = [d for d in (eval_root / run / "camera" for run in runs) if d.is_dir()]
    with_code = [str(d) for d in dirs if count_view_codes(d) > 0]
    if with_code and len(with_code) < len(dirs):
        raise ValueError(
            f"{with_code} used instructions with LIBERO-Plus's view code, the other runs did not. "
            "Evaluate them again with the current scripts/eval.sh"
        )
    if with_code:
        logger.warning("Camera instructions contained the view code; see eval/instructions.py")


def print_comparison(eval_root: Path, first: str, second: str) -> None:
    """Print the paired comparison of two runs for each bench."""
    for bench in BENCHES:
        result = compare_paired(
            load_eval(eval_root / first / bench), load_eval(eval_root / second / bench)
        )
        print(
            f"{bench:>6}: {second} - {first} = {100 * result.gain:+.1f} points. "
            f"Solved only by {first}: {result.only_first}, only by {second}: "
            f"{result.only_second} of {result.n}. McNemar p = {result.p_value:.2g}"
        )


def summarize_bench(
    eval_dir: Path, bench: str, subset: dict[str, Any], allow_partial: bool
) -> pd.DataFrame:
    """Load, check and summarize one bench of one run. Raises ValueError if a check fails.

    Missing benchmark tasks raise unless allow_partial is set; then they only log a warning.
    """
    df = load_eval(eval_dir)

    if bench == "clean":
        expected = CLEAN_TASK_IDS
    else:
        expected = {int(v["lerobot_task_id"]) for v in subset["variants"]}
    missing = missing_task_ids(df, expected)
    if missing:
        message = f"{eval_dir}: {len(missing)} benchmark tasks not evaluated, e.g. {missing[:5]}"
        if not allow_partial:
            raise ValueError(message)
        logger.warning("%s (partial run: not for results/)", message)
    episodes_per_task = df.groupby("task_id").size()
    if episodes_per_task.nunique() != 1:
        raise ValueError(f"{eval_dir}: tasks have different episode counts")

    summary = summarize(df, subset if bench == "camera" else None)
    overall = summary.iloc[0]
    reported = read_reported_overall(eval_dir)
    if not (
        math.isclose(overall["ci_low"], reported.ci_low, abs_tol=1e-9)
        and math.isclose(overall["ci_high"], reported.ci_high, abs_tol=1e-9)
    ):
        raise ValueError(
            f"{eval_dir}: our interval ({overall['ci_low']:.6f}, {overall['ci_high']:.6f}) differs "
            f"from LeRobot's ({reported.ci_low:.6f}, {reported.ci_high:.6f})"
        )
    return summary


def print_table(table: pd.DataFrame) -> None:
    shown = table.assign(
        success=(100 * table["success_rate"]).map("{:5.1f}%".format),
        ci95=[
            f"[{100 * lo:5.1f}, {100 * hi:5.1f}]"
            for lo, hi in zip(table["ci_low"], table["ci_high"], strict=True)
        ],
    )
    print(
        shown[["run", "bench", "group", "n", "n_success", "success", "ci95"]].to_string(index=False)
    )


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args(argv)
    if args.failures is not None:
        try:
            print(count_labels(pd.read_csv(args.failures)).to_string())
        except (FileNotFoundError, ValueError) as err:
            logger.error("%s", err)
            return 1
        return 0
    subset = json.loads(args.subset.read_text(encoding="utf-8"))
    try:
        check_same_instructions(args.eval_root, args.runs)
    except (FileNotFoundError, ValueError) as err:
        logger.error("%s", err)
        return 1

    parts = []
    for run in args.runs:
        for bench in BENCHES:
            eval_dir = args.eval_root / run / bench
            try:
                summary = summarize_bench(eval_dir, bench, subset, args.allow_partial)
            except (FileNotFoundError, ValueError) as err:
                if not args.allow_partial:
                    logger.error("%s", err)
                    logger.error("Finish the run, or pass --allow-partial for a look only")
                    return 1
                logger.warning("%s (continuing: --allow-partial)", err)
                continue
            parts.append(summary.assign(run=run, bench=bench))

    if not parts:
        logger.error("Nothing to summarize")
        return 1
    table = pd.concat(parts, ignore_index=True)
    table = table[["run", "bench", *[c for c in table.columns if c not in ("run", "bench")]]]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False, float_format="%.6f")
    print_table(table)
    logger.info("Wrote %s", args.out)
    if args.headline is not None:
        names = {run: style[0] for run, style in STYLES.items()}
        args.headline.write_text(headline_markdown(table, names), encoding="utf-8")
        logger.info("Wrote %s", args.headline)
    if args.compare is not None:
        try:
            print_comparison(args.eval_root, *args.compare)
        except (FileNotFoundError, ValueError) as err:
            logger.error("%s", err)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
