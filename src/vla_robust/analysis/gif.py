"""Build a side-by-side GIF of two evaluation videos."""

from __future__ import annotations

import io
from collections.abc import Sequence
from itertools import zip_longest
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

VIDEO_FPS = 20  # LeRobot saves one frame per simulator step, at the 20 Hz control rate
_CAPTION_HEIGHT = 28
_GAP = 8


def read_video(path: Path) -> list[Image.Image]:
    """Decode every frame of a video."""
    import av

    with av.open(str(path)) as container:
        arrays = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
    return [Image.fromarray(array) for array in arrays]


def side_by_side(
    left: Sequence[Image.Image],
    right: Sequence[Image.Image],
    captions: tuple[str, str],
    width: int,
) -> list[Image.Image]:
    """Place two videos next to each other, each ``width`` pixels wide, with a caption above.

    A successful episode ends early. The shorter video then holds its last frame, so the viewer
    sees that it is finished while the other one is still trying.
    """
    if not left or not right:
        raise ValueError("both videos need at least one frame")
    font = ImageFont.load_default(size=15)
    frames = []
    last_left, last_right = left[0], right[0]
    for frame_left, frame_right in zip_longest(left, right):
        last_left, last_right = frame_left or last_left, frame_right or last_right
        height = round(width * last_left.height / last_left.width)
        canvas = Image.new("RGB", (2 * width + _GAP, height + _CAPTION_HEIGHT), "white")
        draw = ImageDraw.Draw(canvas)
        for x, image, caption in (
            (0, last_left, captions[0]),
            (width + _GAP, last_right, captions[1]),
        ):
            canvas.paste(image.resize((width, height)), (x, _CAPTION_HEIGHT))
            draw.text((x + 4, 5), caption, fill="black", font=font)
        frames.append(canvas)
    return frames


def encode_gif(frames: Sequence[Image.Image], fps: int, colors: int) -> bytes:
    """Encode frames as an endlessly looping GIF that pauses for two seconds at the end."""
    # GIF allows 256 colors at most. One palette for all frames avoids flickering colors; it is
    # chosen from the first, middle and last frame, so that it fits the whole video.
    samples = [frames[0], frames[len(frames) // 2], frames[-1]]
    stacked = Image.new("RGB", (frames[0].width, frames[0].height * len(samples)))
    for i, sample in enumerate(samples):
        stacked.paste(sample, (0, i * sample.height))
    palette = stacked.quantize(colors=colors)
    small = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    durations = [round(1000 / fps)] * (len(small) - 1) + [2000]
    buffer = io.BytesIO()
    small[0].save(
        buffer,
        format="GIF",
        save_all=True,
        append_images=small[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    return buffer.getvalue()


def make_small_gif(
    left: Sequence[Image.Image],
    right: Sequence[Image.Image],
    captions: tuple[str, str],
    max_bytes: int,
) -> bytes:
    """Encode the pair, lowering size and frame rate until the GIF fits in ``max_bytes``.

    Raises:
        ValueError: If even the smallest setting is too large.
    """
    for width, step, colors in ((320, 2, 128), (280, 2, 64), (240, 4, 64), (200, 4, 32)):
        frames = side_by_side(left[::step], right[::step], captions, width)
        data = encode_gif(frames, VIDEO_FPS // step, colors)
        if len(data) <= max_bytes:
            return data
    raise ValueError(f"could not get the GIF under {max_bytes} bytes")
