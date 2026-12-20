"""Pick LIBERO-Plus task variants and map them to LeRobot task ids.

LIBERO-Plus describes every registered variant in ``task_classification.json``, shaped as
``{suite: [{"id": int, "name": str, "category": str, "difficulty_level": int | null}, ...]}``.

Classification ids start at 1 and follow the order in which the suite registers its tasks.
LeRobot's ``--env.task_ids`` are 0-based positions in that same order, so
``lerobot_task_id = classification_id - 1``. This was checked on 2026-12-18 by comparing task
names for all 10,030 variants of LIBERO-Plus commit 4976dc3 with
``benchmark.get_benchmark_dict()[suite]().get_task(i).name``, which is how LeRobot builds a suite.
Check it again if the LIBERO-Plus commit changes.

Everything here is pure: no simulator, no LIBERO import, so it runs in either env and in tests.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

# classification id - CLASSIFICATION_ID_OFFSET = LeRobot task id (see module docstring)
CLASSIFICATION_ID_OFFSET = 1
ID_MAPPING_NOTE = "lerobot_task_id = classification_id - 1"


@dataclass(frozen=True)
class Variant:
    """One registered LIBERO-Plus task variant, as listed in the classification file.

    Attributes:
        classification_id: The 1-based ``id`` from the classification file.
        name: Variant name; it encodes the base task and the perturbation.
        category: Perturbation category, for example ``"Camera Viewpoints"``.
        difficulty: Difficulty level (1-5), or None where the file gives none.
    """

    classification_id: int
    name: str
    category: str
    difficulty: int | None

    @property
    def lerobot_task_id(self) -> int:
        """The 0-based index LeRobot expects in ``--env.task_ids``."""
        return self.classification_id - CLASSIFICATION_ID_OFFSET


def load_classification(path: Path) -> dict[str, list[Variant]]:
    """Read ``task_classification.json`` into typed records, validating every entry.

    Validation is strict on purpose: a silently misread entry would change which tasks
    every model is scored on.

    Raises:
        ValueError: If the file does not have the expected shape, or ids repeat within a suite.
    """
    raw: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected an object mapping suite names to lists of variants")

    classification: dict[str, list[Variant]] = {}
    for suite, entries in raw.items():
        if not isinstance(entries, list):
            raise ValueError(f"{path}: suite {suite!r} should map to a list")
        variants = [
            _parse_variant(entry, f"{path}: {suite}[{i}]") for i, entry in enumerate(entries)
        ]
        repeated = [
            cid for cid, n in Counter(v.classification_id for v in variants).items() if n > 1
        ]
        if repeated:
            raise ValueError(f"{path}: suite {suite!r} repeats ids {sorted(repeated)}")
        classification[str(suite)] = variants
    return classification


def _parse_variant(entry: object, where: str) -> Variant:
    """Turn one raw JSON entry into a Variant, or raise ValueError naming the entry."""
    if not isinstance(entry, dict):
        raise ValueError(f"{where}: expected an object, got {type(entry).__name__}")
    try:
        cid, name = entry["id"], entry["name"]
        category, difficulty = entry["category"], entry["difficulty_level"]
    except KeyError as err:
        raise ValueError(f"{where}: missing key {err}") from err

    # bool is a subclass of int in Python, so exclude it explicitly.
    if not isinstance(cid, int) or isinstance(cid, bool) or cid < CLASSIFICATION_ID_OFFSET:
        raise ValueError(
            f"{where}: id must be an integer >= {CLASSIFICATION_ID_OFFSET}, got {cid!r}"
        )
    if not isinstance(name, str) or not isinstance(category, str):
        raise ValueError(f"{where}: name and category must be strings")
    if difficulty is not None and (not isinstance(difficulty, int) or isinstance(difficulty, bool)):
        raise ValueError(
            f"{where}: difficulty_level must be an integer or null, got {difficulty!r}"
        )
    return Variant(classification_id=cid, name=name, category=category, difficulty=difficulty)


def select_variants(
    classification: Mapping[str, Sequence[Variant]],
    suite: str,
    category: str,
    levels: Iterable[int] | None = None,
) -> list[Variant]:
    """Return the variants of one suite and category, optionally only some difficulty levels.

    Unknown suites, categories or levels raise instead of returning an empty or partial list,
    so a typo on the command line cannot produce a quietly smaller benchmark.

    Returns:
        Matching variants sorted by classification id.

    Raises:
        ValueError: If the suite, category or any requested level does not exist.
    """
    if suite not in classification:
        raise ValueError(f"Unknown suite {suite!r}. Available: {sorted(classification)}")
    in_category = [v for v in classification[suite] if v.category == category]
    if not in_category:
        available = sorted({v.category for v in classification[suite]})
        raise ValueError(f"Unknown category {category!r} in {suite!r}. Available: {available}")

    if levels is not None:
        wanted = set(levels)
        missing = wanted - {v.difficulty for v in in_category}
        if missing:
            raise ValueError(f"No {category!r} variants with difficulty {sorted(missing)}")
        in_category = [v for v in in_category if v.difficulty in wanted]
    return sorted(in_category, key=lambda v: v.classification_id)


def to_lerobot_task_ids(variants: Iterable[Variant]) -> list[int]:
    """Convert variants to the 0-based ids LeRobot takes in ``--env.task_ids``.

    Raises:
        ValueError: If two variants map to the same id. LeRobot would silently run it once.
    """
    ids = [v.lerobot_task_id for v in variants]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate task ids: each variant must be evaluated exactly once")
    return ids


def shift_kind(name: str) -> str:
    """Say what a camera variant does to the camera: "orbit", "farther" or "turn".

    The variant name ends in five numbers: ``..._view_<h>_<v>_<scale>_<rot>_<rot>_initstate_0``.
    h and v are angles (degrees) around the scene, scale is the distance in percent of the original,
    and the last two turn the camera without moving it. LIBERO-Plus changes one of the three at a
    time; 0, 0, 100, 0, 0 would be the original view.

    Raises:
        ValueError: If the name is not a camera variant, or changes none or several things at once.
    """
    match = re.search(r"_view_(-?\d+)_(-?\d+)_(\d+)_(-?\d+)_(-?\d+)_initstate_", name)
    if match is None:
        raise ValueError(f"not a camera variant: {name!r}")
    horizontal, vertical, scale, turn_1, turn_2 = (int(value) for value in match.groups())
    kinds = {
        "orbit": horizontal != 0 or vertical != 0,
        "farther": scale > 100,
        "turn": turn_1 != 0 or turn_2 != 0,
    }
    changed = [kind for kind, is_changed in kinds.items() if is_changed]
    if len(changed) != 1:
        raise ValueError(f"expected exactly one kind of shift in {name!r}, found {changed}")
    return changed[0]


def count_by_level(variants: Iterable[Variant]) -> dict[str, int]:
    """Count variants per difficulty level, keyed "1", "2", ... and "none" (JSON-ready)."""
    counts = Counter(v.difficulty for v in variants)
    known = sorted(level for level in counts if level is not None)
    result = {str(level): counts[level] for level in known}
    if None in counts:
        result["none"] = counts[None]
    return result


def build_subset_record(
    variants: Sequence[Variant],
    *,
    suite: str,
    category: str,
    levels: Sequence[int] | None,
    source: Mapping[str, str],
) -> dict[str, object]:
    """Assemble the JSON-ready description of an evaluation subset.

    Args:
        variants: The selected variants, in evaluation order.
        suite: Suite the variants come from, for example ``"libero_spatial"``.
        category: Perturbation category that was selected.
        levels: Difficulty levels that were selected, or None for all of them.
        source: Where the classification came from (file, LIBERO-Plus commit, checksum).

    Returns:
        A dict with the settings, the source, per-level counts, the LeRobot task ids and one
        entry per variant. It holds no timestamp, so the same inputs always give the same file.
    """
    task_ids = to_lerobot_task_ids(variants)
    return {
        "suite": suite,
        "category": category,
        "levels": None if levels is None else sorted(levels),
        "source": dict(source),
        "id_mapping": ID_MAPPING_NOTE,
        "n_variants": len(variants),
        "count_by_level": count_by_level(variants),
        "lerobot_task_ids": task_ids,
        "variants": [
            {
                "lerobot_task_id": v.lerobot_task_id,
                "classification_id": v.classification_id,
                "difficulty": v.difficulty,
                "name": v.name,
            }
            for v in variants
        ],
    }
