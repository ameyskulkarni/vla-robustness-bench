"""Confidence intervals for success rates, and a paired test between two models."""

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


def mcnemar_exact(only_first: int, only_second: int) -> float:
    """Two-sided exact McNemar test: the p-value for "both models are equally good".

    Use it when two models ran the *same* tasks. Tasks that both solved or both failed say nothing
    about which one is better, so only the tasks that exactly one model solved count. If the models
    were equally good, each of those would be a fair coin flip. The p-value is the probability of a
    split at least this uneven from fair coin flips.

    Args:
        only_first: Tasks solved by the first model only.
        only_second: Tasks solved by the second model only.
    """
    if only_first < 0 or only_second < 0:
        raise ValueError("counts must not be negative")
    flips = only_first + only_second
    one_side = sum(math.comb(flips, k) for k in range(min(only_first, only_second) + 1))
    return min(1.0, float(2 * one_side / 2**flips))
