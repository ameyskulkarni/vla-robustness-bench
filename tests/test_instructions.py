"""Tests for removing LIBERO-Plus's camera code from instructions."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from vla_robust.eval.instructions import count_view_codes, strip_view_code

SUBSET = Path(__file__).parents[1] / "configs" / "eval" / "camera_subset.json"
CLEAN = "pick up the black bowl on the stove and place it on the plate"


@pytest.mark.parametrize("code", ["0 0 100 2 352", "-30 15 100 0 0"])
def test_code_is_removed(code: str) -> None:
    assert strip_view_code(f"{CLEAN} view {code} initstate 0") == CLEAN


@pytest.mark.parametrize(
    "code",
    [
        "view 0 0 100 0 0 initstate 500",
        "view 0 0 100 0 0 initstate 0 noise 50",
        "table 1",
        "tb 6",
        "light 5",
        "add 10",
        "level5 sample4",
    ],
)
def test_codes_of_other_categories_are_removed(code: str) -> None:
    assert strip_view_code(f"{CLEAN} {code}") == CLEAN


@pytest.mark.parametrize("text", [CLEAN, "move the view 3 box", "view the plate"])
def test_other_text_is_unchanged(text: str) -> None:
    assert strip_view_code(text) == text


def test_every_variant_we_evaluate_becomes_clean() -> None:
    # LIBERO-Plus makes the instruction from the name by replacing "_" with " ".
    variants = json.loads(SUBSET.read_text(encoding="utf-8"))["variants"]
    cleaned = {strip_view_code(v["name"].replace("_", " ")) for v in variants}
    assert len(cleaned) == 10  # the 10 original LIBERO-Spatial sentences
    assert not any("view" in text or "initstate" in text for text in cleaned)


def test_count_view_codes(tmp_path: Path) -> None:
    descriptions = {"a_1": f"{CLEAN} view 0 0 100 2 352 initstate 0", "a_2": CLEAN}
    (tmp_path / "task_descriptions.json").write_text(json.dumps(descriptions))
    assert count_view_codes(tmp_path) == 1
