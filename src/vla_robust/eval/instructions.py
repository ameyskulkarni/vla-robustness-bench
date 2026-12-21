"""Give the policy clean instructions on LIBERO-Plus variants.

LIBERO-Plus builds a camera variant's instruction from its file name, so the perturbation code ends
up in the sentence the policy reads:

    pick up the black bowl ... place it on the plate view 0 0 100 2 352 initstate 0

That breaks the "change one thing at a time" idea: the camera moves *and* the text turns strange. In
a check on 63 variants with the public checkpoint (2026-12-19), success was 18/63 with the code and
32/63 without it. Our evaluations remove it, so the camera score measures only the camera.

The other categories leak codes in the same way ("... on the plate light 5"), so those are removed
too. The "Language Instructions" category is the exception: there the changed sentence is the test.

Consequence: our camera scores can't be compared directly with scores measured on the unmodified
instructions.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

# The code at the end of the sentence, one alternative per LIBERO-Plus naming scheme
_VIEW_CODE = re.compile(
    r" (?:"
    r"view(?: -?\d+){5} initstate \d+(?: noise \d+)?"  # camera, robot start state, sensor noise
    r"|(?:table|tb) \d+"  # background textures
    r"|light \d+"  # light conditions
    r"|add \d+|level\d+ sample\d+"  # objects layout
    r")$"
)


def strip_view_code(instruction: str) -> str:
    """Remove the variant code from an instruction; other instructions are returned unchanged."""
    return _VIEW_CODE.sub("", instruction)


def install_clean_instructions() -> None:
    """Make LIBERO-Plus return tasks with clean instructions, in this process.

    Only ``language`` changes. The task name and files still carry the code, because LIBERO-Plus
    reads the camera position from them.
    """
    from libero.libero import benchmark

    original = benchmark.Benchmark.get_task

    def get_task(self: Any, i: int) -> Any:
        task = original(self, i)
        return task._replace(language=strip_view_code(task.language))

    benchmark.Benchmark.get_task = get_task


def count_view_codes(eval_dir: Path) -> int:
    """Count the evaluated tasks whose instruction still contained a variant code.

    Reads ``task_descriptions.json``, where lerobot-eval records the sentence each policy really
    received, so this checks what happened and not what was configured.
    """
    path = eval_dir / "task_descriptions.json"
    descriptions: dict[str, str] = json.loads(path.read_text(encoding="utf-8"))
    return sum(strip_view_code(text) != text for text in descriptions.values())
