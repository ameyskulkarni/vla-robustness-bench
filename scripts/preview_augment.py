"""Save a picture of what the policy sees during augmented training.

Loads random training frames twice, plain and through the same wrapper that training uses, and
draws them next to each other. Look at it before every augmented run: if the bowl or the plate is
often outside the picture, the action labels no longer match what the image shows, and the
augmentation is too strong.

It also checks on real data that the wrist view changes only as the config allows: not at all,
entirely black (Run C), or covered by one flat rectangle (Run D).

Usage (in the vla env, from the repo root):
    python scripts/preview_augment.py --run configs/runs/run_b_augment.yaml --n 32
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files without needing a display
import matplotlib.pyplot as plt
import torch

from vla_robust.augment.wrapper import AgentviewAugmentedDataset
from vla_robust.config import load_episode_list, load_run_config

logger = logging.getLogger("preview_augment")

SAMPLES_PER_ROW = 4


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", type=Path, required=True, help="run config with an augment block")
    parser.add_argument("--n", type=int, default=32, help="number of frames (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=0, help="picks the frames and the changes")
    parser.add_argument("--out", type=Path, default=Path("results/figures/augment_grid.png"))
    return parser.parse_args(argv)


def draw_grid(samples: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]) -> plt.Figure:
    """Draw (original, augmented, wrist) triples, each image (C, H, W) uint8."""
    titles = ("original", "augmented", "wrist")
    n_rows = -(-len(samples) // SAMPLES_PER_ROW)  # division rounded up
    n_cols = SAMPLES_PER_ROW * len(titles)
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(1.5 * n_cols, 1.7 * n_rows), squeeze=False, layout="constrained"
    )
    for axis in axes.flat:
        axis.axis("off")
    for i, images in enumerate(samples):
        row, first_col = i // SAMPLES_PER_ROW, (i % SAMPLES_PER_ROW) * len(titles)
        for j, (title, image) in enumerate(zip(titles, images, strict=True)):
            if title == "augmented" and not image.any():
                title = "view dropout"
            axes[row, first_col + j].imshow(image.permute(1, 2, 0).numpy())
            axes[row, first_col + j].set_title(title, fontsize=8)
    return fig


def only_a_flat_rectangle_changed(before: torch.Tensor, after: torch.Tensor) -> bool:
    """True if ``after`` equals ``before`` except for one rectangle of a single color (or none)."""
    changed = (before != after).flatten(0, -3).any(dim=0)  # (H, W)
    if not changed.any():
        return True
    rows, cols = changed.any(dim=1).nonzero(), changed.any(dim=0).nonzero()
    inside = after[..., rows.min() : rows.max() + 1, cols.min() : cols.max() + 1]
    first = inside[..., :1, :1]
    return bool((inside == first).all())


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args(argv)
    try:
        cfg = load_run_config(args.run)
        episode_list = load_episode_list(cfg.episodes_file, cfg)
    except (FileNotFoundError, ValueError) as err:
        logger.error("%s", err)
        return 1
    if cfg.augment is None:
        logger.error("%s has no augment block; nothing to preview", args.run)
        return 1

    from lerobot.datasets import LeRobotDataset

    plain = LeRobotDataset(
        cfg.dataset_repo_id,
        revision=cfg.dataset_revision,
        episodes=episode_list.episodes,
        return_uint8=True,  # what lerobot-train uses
    )
    augmented = AgentviewAugmentedDataset(plain, cfg.augment)
    camera = cfg.augment.camera_key
    wrist = next(key for key in plain.meta.camera_keys if key != camera)

    torch.manual_seed(args.seed)
    samples = []
    for index in torch.randperm(len(plain))[: args.n].tolist():
        before, after = plain[index], augmented[index]
        # The wrist view is untouched, entirely black (wrist dropout, Run C) or covered by one
        # flat rectangle (occlusion, Run D). Anything else is a bug.
        if not (
            not after[wrist].any() or only_a_flat_rectangle_changed(before[wrist], after[wrist])
        ):
            logger.error("frame %d: the wrist view changed in another way; it must not", index)
            return 1
        samples.append((before[camera], after[camera], after[wrist]))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    draw_grid(samples).savefig(args.out, dpi=110)
    dropped = sum(not after.any() for _, after, _ in samples)
    wrist_dropped = sum(not wrist_image.any() for _, _, wrist_image in samples)
    logger.info(
        "%d frames: %d with the agentview hidden, %d with the wrist hidden; other wrist views "
        "unchanged",
        len(samples),
        dropped,
        wrist_dropped,
    )
    logger.info("Wrote %s", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
