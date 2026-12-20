"""Sometimes hide the agentview image completely.

The wrist camera rides on the gripper, so a moved scene camera doesn't affect it. A policy that can
also act from the wrist view alone has something to fall back on when the scene view looks wrong.
Hiding the scene view in a fraction of the training samples forces it to learn that.
"""

from __future__ import annotations

import torch


class ViewDropout:
    """Replace an image with black, with probability ``p``.

    The decision is made per sample, so most batches contain both hidden and visible views.
    """

    def __init__(self, p: float) -> None:
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p must be in [0, 1], got {p}")
        self.p = p

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        """Return zeros (black) with probability p, else the same tensor. Any shape and dtype."""
        # torch.rand is in [0, 1), so p=0 never drops and p=1 always drops.
        if torch.rand(()).item() < self.p:
            return torch.zeros_like(image)
        return image
