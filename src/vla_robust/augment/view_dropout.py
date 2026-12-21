"""Sometimes hide one camera completely, so the policy learns to act without it.

Run B hid only the agentview (15% of samples). It learned to act from the wrist view alone, and
came to depend on the wrist camera. Run C also hides the wrist view sometimes, so neither camera
can be trusted blindly:

    one random number u in [0, 1) per sample
    |---- agentview black ----|---- wrist black ----|------------ both visible ------------|
    0                     p_agentview     p_agentview + p_wrist                            1

The two ranges don't overlap, so a sample never has both cameras black: with no image at all,
there is nothing to learn from.
"""

from __future__ import annotations

from typing import Literal

import torch

Hidden = Literal["agentview", "wrist"] | None


class ViewDropout:
    """Pick which camera to hide in one sample: the agentview, the wrist view, or neither.

    The decision is made per sample, so most batches mix all three cases.
    """

    def __init__(self, p_agentview: float, p_wrist: float = 0.0) -> None:
        for name, p in (("p_agentview", p_agentview), ("p_wrist", p_wrist)):
            if not 0.0 <= p <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {p}")
        if p_agentview + p_wrist > 1.0:
            raise ValueError(
                f"p_agentview + p_wrist must be at most 1, got {p_agentview + p_wrist}"
            )
        self.p_agentview = p_agentview
        self.p_wrist = p_wrist

    def choose(self) -> Hidden:
        """Return the camera to hide in this sample, or None to keep both."""
        # torch.rand is in [0, 1), so p=0 never hides and p=1 always hides.
        u = torch.rand(()).item()
        if u < self.p_agentview:
            return "agentview"
        if u < self.p_agentview + self.p_wrist:
            return "wrist"
        return None
