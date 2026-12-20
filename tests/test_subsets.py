"""Tests for LIBERO-Plus subset selection. Uses a 6-entry fixture, no simulator."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from vla_robust.eval.subsets import (
    ID_MAPPING_NOTE,
    Variant,
    build_subset_record,
    count_by_level,
    load_classification,
    select_variants,
    shift_kind,
    to_lerobot_task_ids,
)

FIXTURE = Path(__file__).parent / "fixtures" / "task_classification_small.json"
COMMITTED_SUBSET = Path(__file__).parents[1] / "configs" / "eval" / "camera_subset.json"
CAMERA = "Camera Viewpoints"


@pytest.fixture
def classification() -> dict[str, list[Variant]]:
    return load_classification(FIXTURE)


def write_json(tmp_path: Path, data: object) -> Path:
    path = tmp_path / "classification.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


# ---------- loading ----------


def test_load_parses_typed_records(classification: dict[str, list[Variant]]) -> None:
    assert sorted(classification) == ["libero_object", "libero_spatial"]
    first = classification["libero_spatial"][0]
    assert first == Variant(1, "pick_bowl_table_1", "Background Textures", 2)


def test_load_keeps_missing_difficulty_as_none(classification: dict[str, list[Variant]]) -> None:
    assert classification["libero_spatial"][4].difficulty is None


@pytest.mark.parametrize(
    "entry",
    [
        {"name": "x", "category": CAMERA, "difficulty_level": 1},  # no id
        {"id": 0, "name": "x", "category": CAMERA, "difficulty_level": 1},  # ids start at 1
        {"id": True, "name": "x", "category": CAMERA, "difficulty_level": 1},  # bool is not an id
        {"id": 1, "name": "x", "category": CAMERA, "difficulty_level": "2"},  # level as string
    ],
)
def test_load_rejects_malformed_entries(tmp_path: Path, entry: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        load_classification(write_json(tmp_path, {"libero_spatial": [entry]}))


def test_load_rejects_repeated_ids(tmp_path: Path) -> None:
    entry = {"id": 7, "name": "x", "category": CAMERA, "difficulty_level": 1}
    with pytest.raises(ValueError, match="repeats ids"):
        load_classification(write_json(tmp_path, {"libero_spatial": [entry, entry]}))


# ---------- filtering ----------


def test_select_filters_by_suite_and_category(classification: dict[str, list[Variant]]) -> None:
    selected = select_variants(classification, "libero_spatial", CAMERA)
    assert [v.classification_id for v in selected] == [2, 3, 4]
    assert all(v.category == CAMERA for v in selected)


def test_select_returns_variants_sorted_by_id(classification: dict[str, list[Variant]]) -> None:
    shuffled = {"libero_spatial": list(reversed(classification["libero_spatial"]))}
    selected = select_variants(shuffled, "libero_spatial", CAMERA)
    assert [v.classification_id for v in selected] == [2, 3, 4]


def test_select_by_levels(classification: dict[str, list[Variant]]) -> None:
    selected = select_variants(classification, "libero_spatial", CAMERA, levels=[1])
    assert [v.classification_id for v in selected] == [2, 4]


@pytest.mark.parametrize(
    ("suite", "category", "levels", "message"),
    [
        ("libero_nope", CAMERA, None, "Unknown suite"),
        ("libero_spatial", "camera viewpoints", None, "Unknown category"),  # case matters
        ("libero_spatial", CAMERA, [1, 5], r"difficulty \[5\]"),
    ],
)
def test_select_rejects_unknown_inputs(
    classification: dict[str, list[Variant]],
    suite: str,
    category: str,
    levels: list[int] | None,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        select_variants(classification, suite, category, levels)


# ---------- id offset and counts ----------


def test_lerobot_ids_are_classification_ids_minus_one(
    classification: dict[str, list[Variant]],
) -> None:
    selected = select_variants(classification, "libero_spatial", CAMERA)
    assert to_lerobot_task_ids(selected) == [1, 2, 3]


def test_lerobot_ids_reject_duplicates() -> None:
    variant = Variant(2, "x", CAMERA, 1)
    with pytest.raises(ValueError, match="Duplicate"):
        to_lerobot_task_ids([variant, variant])


def test_count_by_level(classification: dict[str, list[Variant]]) -> None:
    assert count_by_level(classification["libero_spatial"]) == {"1": 2, "2": 1, "3": 1, "none": 1}


def test_record_is_consistent(classification: dict[str, list[Variant]]) -> None:
    selected = select_variants(classification, "libero_spatial", CAMERA)
    source = {"file": "f.json", "libero_plus_commit": "abc", "sha256": "0" * 64}
    record = build_subset_record(
        selected, suite="libero_spatial", category=CAMERA, levels=None, source=source
    )
    assert record["n_variants"] == 3
    assert record["count_by_level"] == {"1": 2, "3": 1}
    assert record["lerobot_task_ids"] == [1, 2, 3]
    assert record["id_mapping"] == ID_MAPPING_NOTE
    assert record["source"] == source
    json.dumps(record)  # must be JSON-serializable


# ---------- kinds of camera shift ----------


@pytest.mark.parametrize(
    ("view", "kind"),
    [("15_0_100_0_0", "orbit"), ("0_0_120_0_0", "farther"), ("0_0_100_2_352", "turn")],
)
def test_shift_kind(view: str, kind: str) -> None:
    assert shift_kind(f"pick_bowl_view_{view}_initstate_0") == kind


@pytest.mark.parametrize(
    "name",
    ["pick_bowl_table_1", "a_view_0_0_100_0_0_initstate_0", "a_view_15_0_120_0_0_initstate_0"],
)
def test_shift_kind_rejects_none_or_several(name: str) -> None:
    with pytest.raises(ValueError):
        shift_kind(name)


# ---------- the committed subset file ----------


@pytest.mark.skipif(not COMMITTED_SUBSET.exists(), reason="subset not generated yet")
def test_committed_subset_is_internally_consistent() -> None:
    record = json.loads(COMMITTED_SUBSET.read_text(encoding="utf-8"))
    variants = record["variants"]
    ids = [v["lerobot_task_id"] for v in variants]
    assert record["lerobot_task_ids"] == ids
    assert ids == sorted(set(ids))  # unique and in order
    assert all(v["lerobot_task_id"] == v["classification_id"] - 1 for v in variants)
    assert record["n_variants"] == len(variants)
    assert sum(record["count_by_level"].values()) == len(variants)
    kinds = [shift_kind(v["name"]) for v in variants]
    assert {kind: kinds.count(kind) for kind in set(kinds)} == {
        "orbit": 238,
        "farther": 76,
        "turn": 62,
    }
