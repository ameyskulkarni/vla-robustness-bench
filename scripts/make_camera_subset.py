"""Write the list of LIBERO-Plus variants that every model is evaluated on.

Finds LIBERO-Plus's task_classification.json (or takes --classification), selects one suite and
perturbation category, and writes a JSON file with the LeRobot task ids, each variant's
difficulty, the count per level, and the LIBERO-Plus commit and checksum of the source file.

Usage (in the vla-plus env, where the LIBERO-Plus fork is importable):
    python scripts/make_camera_subset.py --suite libero_spatial --category "Camera Viewpoints" \
        --out configs/eval/camera_subset.json
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import logging
import subprocess
import sys
from pathlib import Path

from vla_robust.eval.subsets import build_subset_record, load_classification, select_variants

logger = logging.getLogger("make_camera_subset")

# Location inside the fork's top-level `libero/` folder (LIBERO-plus/libero/libero/benchmark/...)
CLASSIFICATION_IN_PACKAGE = Path("libero/benchmark/task_classification.json")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--suite", required=True, help="LIBERO suite, e.g. libero_spatial")
    parser.add_argument("--category", required=True, help='e.g. "Camera Viewpoints"')
    parser.add_argument(
        "--levels", type=int, nargs="+", help="only these difficulty levels (default: all)"
    )
    parser.add_argument(
        "--classification",
        type=Path,
        help="path to task_classification.json (default: found in the installed LIBERO-Plus)",
    )
    parser.add_argument("--out", type=Path, required=True, help="output JSON path")
    return parser.parse_args(argv)


def find_classification_file() -> Path:
    """Locate task_classification.json in the importable `libero` package without importing it.

    `find_spec` only searches; it doesn't run LIBERO's __init__ (which asks questions on first
    use). In the vla env `libero` is the original LIBERO, which has no such file.
    """
    spec = importlib.util.find_spec("libero")
    locations = list(spec.submodule_search_locations or []) if spec else []
    for location in locations:
        candidate = Path(location) / CLASSIFICATION_IN_PACKAGE
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"No {CLASSIFICATION_IN_PACKAGE} under the importable `libero` package ({locations}). "
        "Activate the vla-plus env or pass --classification."
    )


def describe_source(path: Path) -> dict[str, str]:
    """Record where the classification came from: path in its repo, commit and checksum."""
    sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    try:
        repo_root = Path(_git(path.parent, "rev-parse", "--show-toplevel"))
        commit = _git(path.parent, "rev-parse", "HEAD")
        file_in_repo = path.resolve().relative_to(repo_root.resolve()).as_posix()
        if _git(path.parent, "status", "--porcelain", "--", path.name):
            logger.warning("%s has local changes; the commit alone does not describe it", path)
    except (OSError, subprocess.CalledProcessError, ValueError):
        logger.warning("%s is not inside a git checkout; recording no commit", path)
        commit, file_in_repo = "unknown", path.name
    return {"file": file_in_repo, "libero_plus_commit": commit, "sha256": sha256}


def _git(cwd: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(cwd), *args], capture_output=True, text=True, check=True
    )
    return result.stdout.strip()


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args(argv)
    try:
        path = args.classification or find_classification_file()
        variants = select_variants(
            load_classification(path), args.suite, args.category, args.levels
        )
    except (FileNotFoundError, ValueError) as err:
        logger.error("%s", err)
        return 1

    record = build_subset_record(
        variants,
        suite=args.suite,
        category=args.category,
        levels=args.levels,
        source=describe_source(path),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

    logger.info("Read %s", path)
    logger.info("Selected %d %r variants of %s", len(variants), args.category, args.suite)
    logger.info("Per difficulty level: %s", record["count_by_level"])
    logger.info("Wrote %s", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
