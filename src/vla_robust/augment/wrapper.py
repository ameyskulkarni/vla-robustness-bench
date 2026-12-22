"""Plug the augmentation into LeRobot's training dataset.

LeRobot's own image transforms apply to every camera. We need to change the agentview and leave
the wrist view alone, so we wrap the dataset: the wrapper asks the real dataset for a sample,
changes the agentview image, and passes everything else through. The one exception is view
dropout: with ``wrist_dropout_p`` above 0 (Run C) it may also hide the wrist image, never both.
With ``occlusion_p`` above 0 (Run D) a random rectangle may also cover part of either image.

    data loader -> AgentviewAugmentedDataset -> LeRobotDataset -> video files
                   (changes the agentview,
                    sometimes hides one camera,
                    sometimes covers part of one)

This runs inside the data-loader worker processes, on the CPU, so the GPU doesn't wait for it as
long as the workers keep up (``data_s`` in the training log stays near 0).
"""

from __future__ import annotations

from typing import Any

import torch

from vla_robust.augment.camera import CameraAugment
from vla_robust.augment.occlusion import RandomOcclusion
from vla_robust.augment.view_dropout import ViewDropout
from vla_robust.config import AugmentConfig


class AgentviewAugmentedDataset(torch.utils.data.Dataset[dict[str, Any]]):
    """A LeRobot dataset whose ``cfg.camera_key`` image is augmented each time it is read.

    Every other attribute (``meta``, ``episodes``, ``num_frames``, ...) comes from the wrapped
    dataset, so LeRobot's training code can't tell the difference.
    """

    def __init__(self, dataset: Any, cfg: AugmentConfig) -> None:
        """Wrap ``dataset``.

        Raises:
            ValueError: If the dataset has no camera called ``cfg.camera_key``.
        """
        camera_keys = list(dataset.meta.camera_keys)
        if cfg.camera_key not in camera_keys:
            raise ValueError(f"no camera {cfg.camera_key!r} in the dataset; it has {camera_keys}")
        height, width, _channels = dataset.meta.features[cfg.camera_key]["shape"]
        self._dataset = dataset
        self._cfg = cfg
        self._camera = CameraAugment(cfg, image_size=(height, width))
        self._dropout = ViewDropout(cfg.view_dropout_p, cfg.wrist_dropout_p)
        self._occlusion = RandomOcclusion(cfg.occlusion_p, cfg.occlusion_area)
        # The other camera of the dataset is the wrist view. Only needed if it can be hidden.
        others = [key for key in camera_keys if key != cfg.camera_key]
        if cfg.wrist_dropout_p > 0 and len(others) != 1:
            raise ValueError(
                f"wrist dropout needs exactly 2 cameras, the dataset has {camera_keys}"
            )
        self._wrist_key = others[0] if others else None

    def __len__(self) -> int:
        return len(self._dataset)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self._augment(self._dataset[index])

    def __getitems__(self, indices: list[int]) -> list[dict[str, Any]]:
        """Read a whole batch. PyTorch's data loader calls this instead of ``__getitem__``.

        This method must exist. LeRobotDataset has a ``__getitems__``; without ours,
        ``__getattr__`` below would hand the loader that one, and every training image would
        silently skip the augmentation.
        """
        return [self._augment(item) for item in self._dataset.__getitems__(indices)]

    def __getattr__(self, name: str) -> Any:
        # Python calls this only for attributes the wrapper itself doesn't have. Names starting
        # with "_" are not forwarded: while a worker process unpickles the wrapper, `_dataset`
        # does not exist yet, and looking it up here would recurse forever.
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._dataset, name)

    def _augment(self, item: dict[str, Any]) -> dict[str, Any]:
        if not self._cfg.enabled:
            return item
        key = self._cfg.camera_key
        item = {**item, key: self._augment_image(item[key])}
        # Drawn after the image changes, in the same order as in Run B.
        hidden = self._dropout.choose()
        if hidden == "agentview":
            item[key] = torch.zeros_like(item[key])
        elif hidden == "wrist":
            assert self._wrist_key is not None  # guaranteed by __init__
            item[self._wrist_key] = torch.zeros_like(item[self._wrist_key])
        # Last, so that the warp doesn't bend the rectangle: a real obstacle stays a sharp shape.
        # A black camera stays black. Nothing is drawn while occlusion_p is 0 (Runs B and C).
        for camera, name in ((key, "agentview"), (self._wrist_key, "wrist")):
            if camera is not None and hidden != name:
                item[camera] = self._occlusion(item[camera])
        return item

    def _augment_image(self, image: torch.Tensor) -> torch.Tensor:
        """Augment an image and return it in the dtype it came in.

        LeRobot's training dataset yields uint8 in [0, 255], and converts to float on the GPU side.
        The warps and the noise need float32 in [0, 1], so convert there and back. The rounding
        error is at most half of 1/255, far below the noise we add on purpose.
        """
        if image.dtype == torch.uint8:
            as_float = image.to(torch.float32) / 255.0
            augmented = self._camera(as_float)
            return (augmented * 255.0).round().to(torch.uint8)
        return self._camera(image)
