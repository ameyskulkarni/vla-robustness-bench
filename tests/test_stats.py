"""Tests for the Wilson interval."""

from __future__ import annotations

import pytest

from vla_robust.analysis.stats import Z_95, mcnemar_exact, wilson_interval


def test_known_value_9_of_10() -> None:
    # Example in LeRobot's eval_stats docstring: 9/10 -> (0.596, 0.982)
    low, high = wilson_interval(9, 10)
    assert (round(low, 3), round(high, 3)) == (0.596, 0.982)


def test_matches_phase1_eval_info() -> None:
    # Phase 1 smoke eval: 5/5 successes; eval_info.json says
    # pc_success_ci95 = [56.551753521682535, 100.0]
    low, high = wilson_interval(5, 5)
    assert low == pytest.approx(0.56551753521682535, abs=1e-12)
    assert high == 1.0


def test_zero_successes_has_nonzero_width() -> None:
    low, high = wilson_interval(0, 20)
    # Mathematically 0; floating point leaves ~1e-17, identical to LeRobot's function.
    assert low == pytest.approx(0.0, abs=1e-12)
    assert 0.1 < high < 0.2  # the normal approximation would give [0, 0]


def test_all_successes_mirrors_zero_successes() -> None:
    low_all, high_all = wilson_interval(20, 20)
    low_none, high_none = wilson_interval(0, 20)
    assert high_all == 1.0
    assert low_all == pytest.approx(1.0 - high_none)
    assert low_none == pytest.approx(1.0 - high_all)


def test_interval_contains_rate_and_narrows_with_n() -> None:
    low_small, high_small = wilson_interval(7, 10)
    low_big, high_big = wilson_interval(70, 100)
    assert low_small < 0.7 < high_small
    assert (high_big - low_big) < (high_small - low_small)


def test_z_is_the_exact_95_percent_quantile() -> None:
    assert pytest.approx(1.959963984540054) == Z_95


@pytest.mark.parametrize(("successes", "n"), [(0, 0), (-1, 5), (6, 5)])
def test_rejects_impossible_counts(successes: int, n: int) -> None:
    with pytest.raises(ValueError):
        wilson_interval(successes, n)


@pytest.mark.parametrize(("successes", "n"), [(0, 1), (3, 7), (199, 200), (61, 376)])
def test_matches_lerobot_implementation(successes: int, n: int) -> None:
    eval_stats = pytest.importorskip("lerobot.utils.eval_stats")
    assert wilson_interval(successes, n) == pytest.approx(
        eval_stats.wilson_interval(successes, n), abs=1e-12
    )


def test_mcnemar_known_values() -> None:
    assert mcnemar_exact(0, 0) == 1.0  # no task tells the models apart
    assert mcnemar_exact(5, 5) == 1.0
    assert mcnemar_exact(0, 5) == pytest.approx(2 / 32)  # five heads in a row, either way round
    assert mcnemar_exact(5, 19) == mcnemar_exact(19, 5) == pytest.approx(0.00661, abs=1e-5)
