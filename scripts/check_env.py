"""Check that the current environment can run this project.

Prints one line per check and exits with status 1 if any check fails, so it can
be used as a gate before long training or evaluation jobs.

Usage:
    python scripts/check_env.py
"""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

REQUIRED_PYTHON = (3, 12)
EXPECTED_MUJOCO_GL = "egl"


@dataclass(frozen=True)
class CheckResult:
    """Outcome of one environment check."""

    name: str
    ok: bool
    detail: str


def check_python() -> CheckResult:
    ok = sys.version_info[:2] == REQUIRED_PYTHON
    return CheckResult("Python", ok, f"{platform.python_version()} at {sys.executable}")


def check_torch() -> CheckResult:
    try:
        import torch
    except ImportError as err:
        return CheckResult("PyTorch", False, f"import failed: {err}")
    return CheckResult("PyTorch", True, f"{torch.__version__}, built for CUDA {torch.version.cuda}")


def check_gpu() -> CheckResult:
    try:
        import torch
    except ImportError:
        return CheckResult("GPU", False, "PyTorch is missing")
    if not torch.cuda.is_available():
        return CheckResult("GPU", False, "torch.cuda.is_available() is False")
    props = torch.cuda.get_device_properties(0)
    memory_gib = props.total_memory / 1024**3
    detail = f"{props.name}, {memory_gib:.1f} GiB, compute capability {props.major}.{props.minor}"
    return CheckResult("GPU", True, detail)


def git_commit(repo_dir: Path) -> str | None:
    """Return the HEAD commit of the git checkout containing repo_dir, or None."""
    try:
        result = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def check_lerobot() -> CheckResult:
    # LeRobot must come from a pinned git clone, so a missing commit counts as a failure.
    try:
        import lerobot
    except ImportError as err:
        return CheckResult("LeRobot", False, f"import failed: {err}")
    source_dir = Path(lerobot.__file__).resolve().parent
    commit = git_commit(source_dir)
    if commit is None:
        return CheckResult("LeRobot", False, f"{source_dir} is not a git clone, so it is unpinned")
    return CheckResult("LeRobot", True, f"{lerobot.__version__}, commit {commit}")


def check_mujoco_gl() -> CheckResult:
    value = os.environ.get("MUJOCO_GL")
    ok = value == EXPECTED_MUJOCO_GL
    hint = "" if ok else f" (expected {EXPECTED_MUJOCO_GL!r}: headless rendering will fail)"
    return CheckResult("MUJOCO_GL", ok, f"{value!r}{hint}")


def check_libero() -> CheckResult:
    try:
        import libero
    except ImportError as err:
        return CheckResult("libero", False, f"import failed: {err}")
    return CheckResult("libero", True, f"imports from {Path(libero.__file__).parent}")


def check_vla_robust() -> CheckResult:
    try:
        import vla_robust
    except ImportError as err:
        return CheckResult("vla_robust", False, f"import failed (run `pip install -e .`): {err}")
    return CheckResult("vla_robust", True, f"{vla_robust.__version__}")


CHECKS: list[Callable[[], CheckResult]] = [
    check_python,
    check_torch,
    check_gpu,
    check_lerobot,
    check_mujoco_gl,
    check_libero,
    check_vla_robust,
]


def main() -> int:
    results = [check() for check in CHECKS]
    for result in results:
        status = "OK  " if result.ok else "FAIL"
        print(f"[{status}] {result.name:<11} {result.detail}")
    failed = [result.name for result in results if not result.ok]
    if failed:
        print(f"\n{len(failed)} check(s) failed: {', '.join(failed)}")
        return 1
    print("\nAll checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
