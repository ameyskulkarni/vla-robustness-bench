"""Random image changes that imitate a slightly moved camera and different lighting.

The policy fails under camera shifts because it has only ever seen one viewpoint. If the training
images vary, "the bowl is at pixel (120, 90)" stops being a reliable shortcut, and the policy has
to look for the bowl instead.

Limits worth knowing:
  - These are 2D warps of a flat picture. A real camera move also changes what hides what
    (occlusion) and shifts near objects more than far ones (parallax). No 2D warp can do that.
  - The random crop only zooms in. It imitates a camera that moved closer or sideways, never one
    that moved farther away.
"""

from __future__ import annotations

import torch
from torchvision.transforms import v2

from vla_robust.config import AugmentConfig


class CameraAugment:
    """Geometric warp, then color jitter, then sensor noise, with new random values per call.

    The order follows a real camera: where it stands decides the geometry, the light decides the
    colors, and the sensor adds noise last. Noise added before the warp would be smoothed away by
    its interpolation.

    Randomness comes from PyTorch's global generator, which is all torchvision supports. That is
    what we want here: the data loader seeds each worker process differently, so workers don't
    repeat each other's augmentations, and it derives those seeds from the run's seed. For a
    repeatable result elsewhere, call ``torch.manual_seed`` first.
    """

    def __init__(self, cfg: AugmentConfig, image_size: tuple[int, int]) -> None:
        """Build the pipeline.

        Args:
            cfg: Augmentation strengths.
            image_size: (height, width) of the images. Crops are resized back to this size.
        """
        bilinear = v2.InterpolationMode.BILINEAR
        self._pipeline = v2.Compose(
            [
                # --- geometry: imitates a moved camera. Uncovered corners become black.
                v2.RandomResizedCrop(
                    image_size, scale=cfg.crop_scale, ratio=cfg.crop_ratio, antialias=True
                ),
                v2.RandomPerspective(
                    distortion_scale=cfg.perspective_distortion,
                    p=cfg.perspective_p,
                    interpolation=bilinear,
                ),
                v2.RandomRotation(degrees=cfg.rotation_degrees, interpolation=bilinear),
                # --- color: imitates different lighting
                v2.ColorJitter(
                    brightness=cfg.brightness,
                    contrast=cfg.contrast,
                    saturation=cfg.saturation,
                    hue=cfg.hue,
                ),
                # --- sensor noise; clip=True keeps the result in [0, 1]
                v2.GaussianNoise(sigma=cfg.noise_std, clip=True),
            ]
        )

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        """Augment one sample.

        Args:
            image: ``(C, H, W)`` or ``(T, C, H, W)`` float32 in [0, 1]. With a time dimension, all
                T frames get the same warp and colors, as if filmed by one moved camera.

        Returns:
            A new tensor with the same shape, dtype and range.
        """
        augmented: torch.Tensor = self._pipeline(image)
        return augmented
