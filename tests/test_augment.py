"""Tests for the augmentation. A small fake dataset stands in for LeRobot's; no GPU or download."""

from __future__ import annotations

import pickle
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from vla_robust.augment.camera import CameraAugment
from vla_robust.augment.view_dropout import ViewDropout
from vla_robust.augment.wrapper import AgentviewAugmentedDataset
from vla_robust.config import AugmentConfig

AGENTVIEW = "observation.images.image"
WRIST = "observation.images.image2"
SIZE = 32

CFG = AugmentConfig(
    enabled=True,
    camera_key=AGENTVIEW,
    crop_scale=(0.8, 1.0),
    crop_ratio=(0.95, 1.05),
    perspective_distortion=0.2,
    perspective_p=0.5,
    rotation_degrees=5.0,
    brightness=0.3,
    contrast=0.3,
    saturation=0.3,
    hue=0.05,
    noise_std=0.02,
    view_dropout_p=0.0,  # off, so tests of the image changes never get a black image
)


class FakeDataset(torch.utils.data.Dataset[dict[str, Any]]):
    """The parts of LeRobotDataset that the wrapper and the data loader use."""

    def __init__(self, length: int = 8) -> None:
        self.length = length
        self.episodes = [0, 1]
        feature = {"shape": [SIZE, SIZE, 3]}
        self.meta = SimpleNamespace(
            camera_keys=[AGENTVIEW, WRIST], features={AGENTVIEW: feature, WRIST: feature}
        )

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> dict[str, Any]:
        rng = torch.Generator().manual_seed(index)
        shape = (1, 3, SIZE, SIZE)  # LeRobot adds a time dimension of 1 for SmolVLA
        return {
            AGENTVIEW: torch.randint(0, 256, shape, dtype=torch.uint8, generator=rng),
            WRIST: torch.randint(0, 256, shape, dtype=torch.uint8, generator=rng),
            "index": index,
        }

    def __getitems__(self, indices: list[int]) -> list[dict[str, Any]]:
        return [self[i] for i in indices]


# ---------- camera augmentation ----------


@pytest.mark.parametrize("shape", [(3, SIZE, SIZE), (2, 3, SIZE, SIZE)])
def test_shape_dtype_and_range_are_preserved(shape: tuple[int, ...]) -> None:
    augment = CameraAugment(CFG, (SIZE, SIZE))
    for seed in range(20):
        torch.manual_seed(seed)
        out = augment(torch.rand(shape))
        assert out.shape == shape
        assert out.dtype == torch.float32
        assert out.min() >= 0.0
        assert out.max() <= 1.0


def test_same_seed_same_result_and_new_values_each_call() -> None:
    augment = CameraAugment(CFG, (SIZE, SIZE))
    image = torch.rand(3, SIZE, SIZE)
    torch.manual_seed(0)
    first, second = augment(image), augment(image)
    torch.manual_seed(0)
    assert torch.equal(augment(image), first)
    assert not torch.equal(first, second)


# ---------- view dropout ----------


def test_dropout_rate() -> None:
    torch.manual_seed(0)
    dropout, image = ViewDropout(0.15), torch.ones(1)
    dropped = sum(dropout(image).item() == 0.0 for _ in range(10_000))
    assert dropped / 10_000 == pytest.approx(0.15, abs=0.02)


def test_dropout_extremes_and_bad_probability() -> None:
    image = torch.ones(3, 4, 4)
    assert all(torch.equal(ViewDropout(0.0)(image), image) for _ in range(100))
    assert not any(ViewDropout(1.0)(image).any() for _ in range(100))
    with pytest.raises(ValueError, match="p must be"):
        ViewDropout(1.5)


# ---------- dataset wrapper ----------


def test_only_the_agentview_changes() -> None:
    plain = FakeDataset()
    before, after = plain[0], AgentviewAugmentedDataset(plain, CFG)[0]
    assert not torch.equal(after[AGENTVIEW], before[AGENTVIEW])
    assert after[AGENTVIEW].dtype == torch.uint8
    assert after[AGENTVIEW].shape == before[AGENTVIEW].shape
    assert torch.equal(after[WRIST], before[WRIST])
    assert after["index"] == before["index"]


def test_disabled_is_the_identity() -> None:
    plain = FakeDataset()
    wrapped = AgentviewAugmentedDataset(plain, replace(CFG, enabled=False, view_dropout_p=1.0))
    assert torch.equal(wrapped[0][AGENTVIEW], plain[0][AGENTVIEW])


@pytest.mark.parametrize("num_workers", [0, 2])
def test_batches_from_a_real_data_loader_are_augmented(num_workers: int) -> None:
    # The loader reads batches through __getitems__. If the wrapper only forwarded that method,
    # training would silently get plain images. Worker processes also prove the wrapper survives
    # being pickled, which LeRobot's "spawn" workers need.
    plain = FakeDataset()
    loader = torch.utils.data.DataLoader(
        AgentviewAugmentedDataset(plain, replace(CFG, view_dropout_p=1.0)),
        batch_size=4,
        num_workers=num_workers,
        multiprocessing_context="spawn" if num_workers else None,
    )
    batches = list(loader)
    assert len(batches) == 2
    assert not any(batch[AGENTVIEW].any() for batch in batches)  # p=1: every image is hidden
    assert torch.equal(batches[0][WRIST][0], plain[0][WRIST])


def test_wrapper_forwards_other_attributes() -> None:
    plain = FakeDataset()
    wrapped = AgentviewAugmentedDataset(plain, CFG)
    assert len(wrapped) == len(plain)
    assert wrapped.meta is plain.meta
    assert wrapped.episodes == [0, 1]
    with pytest.raises(AttributeError):
        _ = wrapped.does_not_exist
    assert len(pickle.loads(pickle.dumps(wrapped))) == len(plain)


def test_unknown_camera_is_rejected() -> None:
    with pytest.raises(ValueError, match="no camera 'observation.images.typo'"):
        AgentviewAugmentedDataset(FakeDataset(), replace(CFG, camera_key="observation.images.typo"))
