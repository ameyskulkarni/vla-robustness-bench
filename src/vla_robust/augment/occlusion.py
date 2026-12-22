"""Random occlusion for training (Run D): a flat-color rectangle over a random part of an image.

Run C learned to act when a whole camera is black. Run D also meets the in-between case: part of
an image is hidden, as when an object stands in front of the camera. The rectangle has a random
size, shape, place and color, so the policy can't learn one fixed pattern to ignore.

The evaluation (vla_robust/eval/occlusion.py) also uses a mosaic look that training never does,
to test whether the robustness carries over to an occluder the policy has not seen.
"""

from __future__ import annotations

import math

import torch


class RandomOcclusion:
    """With probability ``p``, paint one flat random-color rectangle into the image.

    Randomness comes from PyTorch's global generator, as in CameraAugment, so each data-loader
    worker draws different rectangles. With ``p == 0`` nothing is drawn at all, so the random
    stream of the other augmentations is exactly what it would be without this class.
    """

    def __init__(
        self, p: float, area: tuple[float, float], aspect: tuple[float, float] = (0.5, 2.0)
    ) -> None:
        """Set the strength.

        Args:
            p: Probability of occluding a given image.
            area: Range of the rectangle's area, as a fraction of the image area.
            aspect: Range of width / height, sampled evenly on a log scale.

        Raises:
            ValueError: If a value is out of range.
        """
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p must be in [0, 1], got {p}")
        if not 0.0 < area[0] <= area[1] <= 1.0:
            raise ValueError(f"area must satisfy 0 < smallest <= largest <= 1, got {area}")
        if not 0.0 < aspect[0] <= aspect[1]:
            raise ValueError(f"aspect must satisfy 0 < smallest <= largest, got {aspect}")
        self._p = p
        self._area = area
        self._log_aspect = (math.log(aspect[0]), math.log(aspect[1]))

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        """Occlude one sample, or return it unchanged.

        Args:
            image: ``(C, H, W)`` or ``(T, C, H, W)``, uint8 in [0, 255] or float in [0, 1]. With a
                time dimension, all T frames get the same rectangle.

        Returns:
            A new tensor with the same shape and dtype, or ``image`` itself if not occluded.
        """
        if self._p == 0.0 or torch.rand(()) >= self._p:
            return image
        channels, height, width = image.shape[-3:]
        area = height * width * _uniform(*self._area)
        aspect = math.exp(_uniform(*self._log_aspect))
        h = min(height, max(1, round(math.sqrt(area / aspect))))
        w = min(width, max(1, round(math.sqrt(area * aspect))))
        top = int(torch.randint(0, height - h + 1, ()))
        left = int(torch.randint(0, width - w + 1, ()))
        color = torch.rand(channels)
        if image.dtype == torch.uint8:
            color = (color * 255).round()
        occluded = image.clone()
        occluded[..., top : top + h, left : left + w] = color.to(image.dtype).view(channels, 1, 1)
        return occluded


def _uniform(low: float, high: float) -> float:
    return low + (high - low) * float(torch.rand(()))
