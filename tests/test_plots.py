"""Tests for the results figure. Draws into memory, no display needed."""

from __future__ import annotations

import pandas as pd

from vla_robust.analysis.plots import STYLES, plot_probes, plot_success


def fake_summary(runs: list[str]) -> pd.DataFrame:
    """The columns scripts/summarize.py writes, including rates of exactly 0 and 1."""
    groups = [("clean", "overall", 1.0), ("camera", "overall", 0.4)]
    groups += [("camera", f"level_{i}", 0.2 * (i - 1)) for i in range(1, 6)]
    rows = [
        {
            "run": run,
            "bench": bench,
            "group": group,
            "n": 20,
            "success_rate": rate,
            "ci_low": max(0.0, rate - 0.1) if rate < 1 else 0.84,
            "ci_high": min(1.0, rate + 0.1),
        }
        for run in runs
        for bench, group, rate in groups
    ]
    return pd.DataFrame(rows)


def test_one_line_per_model_over_the_levels() -> None:
    runs = ["public", "run_a", "run_b"]
    figure = plot_success(fake_summary(runs), "a title")
    overview, levels = figure.axes
    assert len(levels.containers) == len(runs)
    for container in levels.containers:
        assert len(container.lines[0].get_xdata()) == 5
    assert len(overview.containers) == len(runs)
    labels = [text.get_text() for text in figure.legends[0].get_texts()]
    assert labels == [STYLES[run][0] for run in runs]


def test_color_belongs_to_the_model_not_its_position() -> None:
    alone = plot_success(fake_summary(["run_b"]), "").axes[1].containers[0].lines[0]
    together = plot_success(fake_summary(["run_a", "run_b"]), "").axes[1].containers[1].lines[0]
    assert alone.get_color() == together.get_color() == STYLES["run_b"][1]


def test_probe_figure_has_both_panels_and_skips_missing_tests() -> None:
    rows = [
        {"run": run, "bench": bench, "group": group, "n": 10, "success_rate": 0.5}
        | {"ci_low": 0.2, "ci_high": 0.8}
        for run in ("run_a", "run_c")
        for bench, group in [("camera", "overall"), ("probe", "black_wrist"), ("probe", "light")]
    ]
    figure = plot_probes(pd.DataFrame(rows), "")
    cameras, other = figure.axes
    assert len(cameras.containers) == len(other.containers) == 2
    assert len(cameras.containers[0].lines[0].get_xdata()) == 2  # scene camera black: no result
    assert cameras.containers[1].lines[0].get_color() == STYLES["run_c"][1]
