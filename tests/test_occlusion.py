"""Tests for the occlusion test (eval) and the occlusion augmentation (training). No simulator."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from test_augment import AGENTVIEW, CFG, WRIST, FakeDataset
from vla_robust.augment.occlusion import RandomOcclusion
from vla_robust.augment.wrapper import AgentviewAugmentedDataset
from vla_robust.eval import occlusion
from vla_robust.eval.occlusion import (
    CONDITIONS,
    GRAY,
    Occluder,
    box_around,
    episode_rng,
    make_patch,
    paint,
    pop_occlusion_flag,
    random_box,
    side_pixels,
)

H = W = 360

# ---------- geometry ----------


def test_box_is_centered_and_keeps_its_size_at_the_edges() -> None:
    assert box_around((180, 180), 90, H, W) == (135, 225, 135, 225)
    for center in [(0, 0), (359, 359), (5, 300), (-40, 400)]:
        top, bottom, left, right = box_around(center, 90, H, W)
        assert (bottom - top, right - left) == (90, 90)
        assert top >= 0 and bottom <= H and left >= 0 and right <= W


def test_random_box_is_inside_and_repeatable() -> None:
    boxes = [random_box(episode_rng(3, 7), 90, H, W) for _ in range(2)]
    assert boxes[0] == boxes[1]
    for seed in range(50):
        top, bottom, left, right = random_box(np.random.default_rng(seed), 90, H, W)
        assert top >= 0 and bottom <= H and left >= 0 and right <= W and bottom - top == 90


def test_episode_generator_depends_on_task_and_start_state_only() -> None:
    draw = lambda task, state: episode_rng(task, state).integers(0, 10**9)  # noqa: E731
    assert draw(2, 5) == draw(2, 5)
    assert len({draw(2, 5), draw(2, 6), draw(3, 5)}) == 3


def test_sizes() -> None:
    assert side_pixels(CONDITIONS["target_medium"], H, W) == 90
    sides = [CONDITIONS[f"target_{s}"].side for s in ("small", "medium", "large")]
    assert sides == sorted(sides)


def test_patches() -> None:
    gray = make_patch("gray", 54, H, np.random.default_rng(0))
    assert gray.shape == (54, 54, 3) and gray.dtype == np.uint8 and (gray == GRAY).all()
    mosaic = make_patch("mosaic", 90, H, np.random.default_rng(0))
    assert mosaic.shape == (90, 90, 3) and mosaic.dtype == np.uint8
    assert len(np.unique(mosaic.reshape(-1, 3), axis=0)) > 20  # many colored tiles
    assert np.array_equal(mosaic, make_patch("mosaic", 90, H, np.random.default_rng(0)))


def test_paint_leaves_the_input_alone() -> None:
    image = np.zeros((H, W, 3), dtype=np.uint8)
    painted = paint(image, (10, 20, 30, 40), np.full((10, 10, 3), 7, dtype=np.uint8))
    assert not image.any()
    assert (painted[10:20, 30:40] == 7).all() and painted.sum() == 7 * 300


def test_bad_occluders_are_rejected() -> None:
    with pytest.raises(ValueError, match="camera"):
        Occluder("top", "target", 0.2, "gray")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="side"):
        Occluder("agentview", "target", 0.0, "gray")
    with pytest.raises(ValueError, match="look"):
        Occluder("agentview", "target", 0.2, "noise")  # type: ignore[arg-type]


# ---------- flag ----------


def test_flag_is_removed_and_returned() -> None:
    assert pop_occlusion_flag(["--a=1", "--occlusion=target_small"]) == ("target_small", ["--a=1"])
    assert pop_occlusion_flag(["--a=1"]) == (None, ["--a=1"])


@pytest.mark.parametrize(
    "args",
    [
        ["--occlusion=nope"],
        ["--occlusion"],
        ["--occlusion=target_small", "--occlusion=wrist_medium"],
    ],
)
def test_bad_flag_is_an_error(args: list[str]) -> None:
    with pytest.raises(ValueError, match="--occlusion"):
        pop_occlusion_flag(args)


# ---------- the patched environment, with a fake LeRobot LiberoEnv ----------


class FakeLiberoEnv:
    """The attributes of LeRobot's LiberoEnv that the patch reads."""

    def __init__(self, task_id: int = 4) -> None:
        self.task_id = task_id
        self.init_state_id = 0
        self._init_states = list(range(50))
        self.observation_height, self.observation_width = H, W
        self._env = None  # the simulator; target_center is replaced in these tests

    def reset(self, seed: Any = None, **kwargs: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        self.init_state_id += 1
        return self._format_raw_obs(None), {}

    def _format_raw_obs(self, raw_obs: Any) -> dict[str, Any]:
        blank = np.zeros((H, W, 3), dtype=np.uint8)
        return {"pixels": {"image": blank, "image2": blank.copy()}}


@pytest.fixture
def fake_env(monkeypatch: pytest.MonkeyPatch) -> type[FakeLiberoEnv]:
    """Make install_occlusion patch FakeLiberoEnv instead of LeRobot's class."""
    from lerobot.sim.integrations import libero

    class Env(FakeLiberoEnv):
        pass

    monkeypatch.setattr(libero, "LiberoEnv", Env)
    monkeypatch.setattr(occlusion, "target_center", lambda *args: (100.0, 250.0))
    return Env


def test_target_square_is_drawn_at_reset_and_on_every_later_frame(
    fake_env: type[FakeLiberoEnv], tmp_path: Path
) -> None:
    log = tmp_path / "occlusions.jsonl"
    occlusion.install_occlusion("target_medium", log)
    env = fake_env()
    first, _ = env.reset()
    later = env._format_raw_obs(None)
    for observation in (first, later):
        image = observation["pixels"]["image"]
        assert (image[55:145, 205:295] == GRAY).all()  # 90 px around (100, 250)
        assert image.sum() == GRAY * 90 * 90 * 3  # nothing else
        assert not observation["pixels"]["image2"].any()  # the wrist view is untouched
    record = json.loads(log.read_text().splitlines()[0])
    assert record["box"] == [55, 145, 205, 295] and record["task_id"] == 4
    assert record["start_state"] == 0


def test_random_square_depends_on_the_episode_not_the_run(fake_env: type[FakeLiberoEnv]) -> None:
    occlusion.install_occlusion("wrist_medium")
    first_run, second_run = fake_env(), fake_env()
    boxes = []
    for env in (first_run, second_run):
        observation, _ = env.reset()
        assert not observation["pixels"]["image"].any()  # the scene camera is untouched
        boxes.append(np.argwhere(observation["pixels"]["image2"]).min(axis=0)[:2].tolist())
    assert boxes[0] == boxes[1]  # same task, same start state: same square for every model
    next_episode, _ = first_run.reset()
    assert np.argwhere(next_episode["pixels"]["image2"]).min(axis=0)[:2].tolist() != boxes[0]


def test_unknown_condition_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown occlusion condition"):
        occlusion.install_occlusion("everything")


# ---------- training augmentation ----------


def test_off_changes_nothing_and_draws_no_random_numbers() -> None:
    image = torch.randint(0, 256, (1, 3, 32, 32), dtype=torch.uint8)
    torch.manual_seed(0)
    assert RandomOcclusion(0.0, (0.02, 0.16))(image) is image
    after = torch.rand(())
    torch.manual_seed(0)
    assert torch.equal(after, torch.rand(()))  # the random stream of Run C is unchanged


@pytest.mark.parametrize("dtype", [torch.uint8, torch.float32])
def test_on_paints_one_flat_rectangle_in_every_frame(dtype: torch.dtype) -> None:
    torch.manual_seed(0)
    occlude = RandomOcclusion(1.0, (0.05, 0.1))
    for _ in range(30):
        image = torch.zeros(2, 3, 64, 64, dtype=dtype)  # zeros: a color of 0 is unlikely
        out = occlude(image)
        assert out.dtype == dtype and out.shape == image.shape and not image.any()
        changed = (out != 0).any(dim=1)  # (T, H, W)
        assert torch.equal(changed[0], changed[1])  # the same rectangle in both frames
        rows, cols = changed[0].any(dim=1).nonzero(), changed[0].any(dim=0).nonzero()
        h, w = int(rows.max() - rows.min() + 1), int(cols.max() - cols.min() + 1)
        assert 0.04 * 64 * 64 <= h * w <= 0.12 * 64 * 64  # the area range, give or take rounding
        rectangle = out[..., rows.min() : rows.max() + 1, cols.min() : cols.max() + 1]
        assert (rectangle == rectangle[..., :1, :1]).all()  # one flat color


def test_bad_strengths_are_rejected() -> None:
    with pytest.raises(ValueError, match="p must be"):
        RandomOcclusion(1.5, (0.02, 0.16))
    with pytest.raises(ValueError, match="area"):
        RandomOcclusion(0.5, (0.2, 0.1))


def test_wrapper_occludes_both_cameras_but_keeps_black_ones_black() -> None:
    torch.manual_seed(0)
    plain = FakeDataset(length=200)
    cfg = replace(CFG, view_dropout_p=0.3, wrist_dropout_p=0.3, occlusion_p=1.0)
    wrapped = AgentviewAugmentedDataset(plain, cfg)
    wrist_covered = 0
    for index in range(len(plain)):
        item, before = wrapped[index], plain[index]
        agentview_black, wrist_black = not item[AGENTVIEW].any(), not item[WRIST].any()
        assert not (agentview_black and wrist_black)
        if not wrist_black:
            wrist_covered += not torch.equal(item[WRIST], before[WRIST])
    assert wrist_covered > 120  # every visible wrist image, about 140 of 200


def test_runs_b_and_c_never_occlude() -> None:
    plain = FakeDataset()
    wrapped = AgentviewAugmentedDataset(plain, replace(CFG, wrist_dropout_p=0.0))
    assert all(torch.equal(wrapped[i][WRIST], plain[i][WRIST]) for i in range(len(plain)))


# ---------- analysis ----------


def _write(folder: Path, outcomes: dict[int, list[bool]], squares: list[int] | None) -> Path:
    from test_results import fake_eval_info

    folder.mkdir(parents=True)
    (folder / "eval_info.json").write_text(json.dumps(fake_eval_info(outcomes)))
    if squares is not None:
        lines = [
            json.dumps({"condition": folder.name, "task_id": task, "start_state": state})
            for task in outcomes
            for state in range(squares[task])
        ]
        (folder / "occlusions.jsonl").write_text("\n".join(lines) + "\n")
    return folder


def test_check_finds_episodes_without_a_square(tmp_path: Path) -> None:
    from vla_robust.analysis.occlusion import check

    outcomes = {0: [True, False], 1: [True, True]}
    assert check(_write(tmp_path / "a" / "target_small", outcomes, [2, 3])) == []
    problems = check(_write(tmp_path / "b" / "target_small", outcomes, [2, 1]))
    assert problems == ["task 1: 2 episodes but 1 squares"]
    assert "missing" in check(_write(tmp_path / "c" / "target_small", outcomes, None))[0]


def test_report_pairs_each_run_with_its_clean_test(tmp_path: Path) -> None:
    from vla_robust.analysis.occlusion import main

    _write(tmp_path / "eval" / "run_a" / "clean", {0: [True] * 4}, None)
    _write(tmp_path / "occ" / "run_a" / "target_medium", {0: [True, False, False, True]}, [4])
    _write(tmp_path / "eval" / "run_b" / "clean", {0: [True] * 4}, None)
    _write(tmp_path / "occ" / "run_b" / "target_medium", {0: [True] * 4}, [4])
    md, png = tmp_path / "out.md", tmp_path / "out.png"
    args = ["report", "--occlusion-root", str(tmp_path / "occ"), "--eval-root"]
    args += [str(tmp_path / "eval"), "--probe-root", str(tmp_path / "probe")]
    assert main([*args, "--markdown", str(md), "--figure", str(png)]) == 0
    text = md.read_text()
    assert "| Gray on the bowl, 25% side | 50.0 | 100.0 |" in text
    assert "| Gray on the bowl, 25% side | -50.0 (p=0.5) | +0.0 (p=1) |" in text
    assert png.stat().st_size > 10_000


def test_projection_of_simple_points() -> None:
    from vla_robust.eval.occlusion import project

    # A camera at the origin looking along -z (MuJoCo's convention), 90 degree field of view.
    eye = np.eye(3)
    origin = np.zeros(3)
    assert project(origin, eye, 90.0, np.array([0.0, 0.0, -1.0]), 100, 100) == (50.0, 50.0)
    row, col = project(origin, eye, 90.0, np.array([0.5, 0.5, -1.0]), 100, 100)
    assert (row, col) == pytest.approx((25.0, 75.0))  # up and right: smaller row, larger column
