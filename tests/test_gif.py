"""Tests for the side-by-side GIF, on small generated frames."""

from __future__ import annotations

import io

import pytest
from PIL import Image

from vla_robust.analysis.gif import make_small_gif, side_by_side

RED = [Image.new("RGB", (40, 40), (100 + 15 * i, 0, 0)) for i in range(10)]
BLUE = [Image.new("RGB", (40, 40), (0, 0, 200 + i)) for i in range(4)]


def test_shorter_video_holds_its_last_frame() -> None:
    frames = side_by_side(RED, BLUE, ("Baseline: fail", "Augmented: success"), width=40)
    assert len(frames) == len(RED)
    right_side = (40 + 8 + 20, frames[0].height - 10)
    assert frames[-1].getpixel(right_side) == (0, 0, 203)  # BLUE's last frame


def test_gif_is_animated_and_small_enough() -> None:
    data = make_small_gif(RED, BLUE, ("a", "b"), max_bytes=500_000)
    assert len(data) <= 500_000
    assert getattr(Image.open(io.BytesIO(data)), "n_frames", 1) > 1


def test_impossible_size_is_an_error() -> None:
    with pytest.raises(ValueError, match="could not get the GIF under"):
        make_small_gif(RED, BLUE, ("a", "b"), max_bytes=10)
