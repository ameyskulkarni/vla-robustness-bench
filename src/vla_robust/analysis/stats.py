"""Confidence intervals for success rates."""

from __future__ import annotations

import math
from statistics import NormalDist

# Two-sided 95% normal quantile, 1.95996... LeRobot computes z the same way, so intervals from
# wilson_interval match `pc_success_ci95` in eval_info.json exactly, not just to 3 decimals.
Z_95 = NormalDist().inv_cdf(0.975)


def wilson_interval(successes: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson score interval for a success rate, as proportions in [0, 1].

    Unlike the normal approximation p ± z·sqrt(p(1-p)/n), it never leaves [0, 1] and does not
    collapse to zero width at 0/n or n/n, which is where small robot evaluations often land.

    Raises:
        ValueError: If n < 1 or successes is outside [0, n].
    """
    if n < 1 or not 0 <= successes <= n:
        raise ValueError(f"impossible counts: {successes} successes out of {n} trials")
    p = successes / n
    z2 = z * z
    denominator = 1.0 + z2 / n
    centre = (p + z2 / (2.0 * n)) / denominator
    half_width = z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n)) / denominator
    return max(0.0, centre - half_width), min(1.0, centre + half_width)
