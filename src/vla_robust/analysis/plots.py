"""Figures of success rates. Functions return a matplotlib figure; scripts save it."""

from __future__ import annotations

import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

# Each model keeps its color in every figure. These three stay distinguishable with the common
# forms of color blindness; different markers carry the same information without color.
STYLES = {
    "public": ("Public checkpoint", "#00b894", "s"),
    "run_a": ("Run A: baseline", "#257de0", "o"),
    "run_b": ("Run B: augmented", "#f47230", "D"),
    "run_c": ("Run C: + wrist dropout", "#6a4ce2", "^"),
    "run_d": ("Run D: + occlusion", "#008a17", "v"),
}
_SPARE_COLORS = ("#6a4ce2", "#ee7fac", "#008a17")

# (bench, group) in the summary table -> tick label
_OVERVIEW = {
    ("clean", "overall"): "Clean",
    ("camera", "overall"): "All camera\nshifts",
    ("camera", "shift_orbit"): "Orbits\nthe scene",
    ("camera", "shift_turn"): "Turns\nin place",
    ("camera", "shift_farther"): "Moves\nfarther away",
}
_LEVELS = {("camera", f"level_{i}"): str(i) for i in range(1, 6)}
# Follow-up tests (scripts/probe.sh). ("camera", "overall") is the normal camera test.
_PROBE_CAMERAS = {
    ("camera", "overall"): "Both cameras\nvisible",
    ("probe", "black_agentview"): "Scene camera\nblack",
    ("probe", "black_wrist"): "Wrist camera\nblack",
}
# Occlusion test (scripts/occlusion.sh). ("clean", "overall") is the same episodes without a square.
_OCCLUSION_SIZES = {
    ("clean", "overall"): "None",
    ("occlusion", "target_small"): "15%",
    ("occlusion", "target_medium"): "25%",
    ("occlusion", "target_large"): "35%",
}
_OCCLUSION_KINDS = {
    ("occlusion", "target_medium"): "Gray,\non the bowl",
    ("occlusion", "random_medium"): "Gray,\nrandom place",
    ("occlusion", "mosaic_medium"): "Mosaic, on the bowl\n(look not trained)",
    ("occlusion", "wrist_medium"): "Gray, on the\nwrist camera",
}
_PROBE_OTHER = {
    ("probe", "light"): "Lighting",
    ("probe", "textures"): "Table\ntextures",
    ("probe", "layout"): "Object\nlayout",
    ("probe", "robot_start"): "Robot start\npose",
}

_INK, _MUTED, _GRID = "#191919", "#666666", "#e6e6e6"


def plot_success(table: pd.DataFrame, title: str) -> Figure:
    """Success rate of every model, with 95% Wilson intervals.

    Left: clean tasks, all camera shifts, and each kind of shift. Right: LIBERO-Plus difficulty
    levels, where a higher level means that more of its reference models failed (it does not mean
    that the camera moved farther).

    Args:
        table: Output of ``scripts/summarize.py``, with columns run, bench, group, n,
            success_rate, ci_low, ci_high.
        title: Figure title; best used to state the finding.
    """
    runs = list(dict.fromkeys(table["run"]))
    figure = Figure(figsize=(11, 4.8), layout="constrained")
    overview, levels = figure.subplots(1, 2, sharey=True, width_ratios=[1.15, 1])
    _draw_panel(overview, table, runs, _OVERVIEW, connect=False)
    _draw_panel(levels, table, runs, _LEVELS, connect=True)
    overview.set_ylabel("Success rate (%), with 95% interval", color=_INK)
    overview.set_ylim(0, 100)
    levels.set_xlabel("LIBERO-Plus difficulty level (camera shifts)", color=_INK)
    figure.suptitle(title, color=_INK, fontsize=13, x=0.01, ha="left")
    handles, labels = overview.get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=len(runs), frameon=False)
    return figure


def plot_probes(table: pd.DataFrame, title: str) -> Figure:
    """Success rate of every model in the follow-up tests, with 95% Wilson intervals.

    Left: the camera test with one camera replaced by black, which shows the camera each model
    relies on. Right: other kinds of change that no model was trained on.

    Args:
        table: Columns run, bench, group, n, success_rate, ci_low, ci_high; bench is "camera"
            for the normal camera test and "probe" for the follow-up tests.
        title: Figure title.
    """
    runs = list(dict.fromkeys(table["run"]))
    figure = Figure(figsize=(11, 4.6), layout="constrained")
    cameras, other = figure.subplots(1, 2, sharey=True, width_ratios=[3, 4])
    _draw_panel(cameras, table, runs, _PROBE_CAMERAS, connect=False)
    _draw_panel(other, table, runs, _PROBE_OTHER, connect=False)
    cameras.set_ylabel("Success rate (%), with 95% interval", color=_INK)
    cameras.set_ylim(0, 100)
    cameras.set_title("Camera-shift scenes, one camera hidden", color=_INK, loc="left", fontsize=11)
    other.set_title("Other changes, never trained on", color=_INK, loc="left", fontsize=11)
    figure.suptitle(title, color=_INK, fontsize=13, x=0.01, ha="left")
    handles, labels = cameras.get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=len(runs), frameon=False)
    return figure


def plot_occlusion(table: pd.DataFrame, title: str) -> Figure:
    """Success rate of every model in the occlusion test, with 95% Wilson intervals.

    Left: a gray square over the bowl to pick up, growing in size (side as % of the image side).
    Right: squares of 25% side, of different kinds.

    Args:
        table: Columns run, bench, group, n, success_rate, ci_low, ci_high; bench is "clean" for
            the clean test and "occlusion" for the occlusion conditions.
        title: Figure title.
    """
    runs = list(dict.fromkeys(table["run"]))
    figure = Figure(figsize=(11, 4.6), layout="constrained")
    sizes, kinds = figure.subplots(1, 2, sharey=True, width_ratios=[4, 4])
    _draw_panel(sizes, table, runs, _OCCLUSION_SIZES, connect=True)
    _draw_panel(kinds, table, runs, _OCCLUSION_KINDS, connect=False)
    sizes.set_ylabel("Success rate (%), with 95% interval", color=_INK)
    sizes.set_ylim(0, 100)
    sizes.set_title(
        "Gray square over the bowl, by side length", color=_INK, loc="left", fontsize=11
    )
    kinds.set_title("Squares of 25% side, by kind", color=_INK, loc="left", fontsize=11)
    figure.suptitle(title, color=_INK, fontsize=13, x=0.01, ha="left")
    handles, labels = sizes.get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=len(runs), frameon=False)
    return figure


def _draw_panel(
    axes: Axes,
    table: pd.DataFrame,
    runs: list[str],
    groups: dict[tuple[str, str], str],
    *,
    connect: bool,
) -> None:
    """Draw one point with an error bar per run and group, the runs side by side."""
    spare = iter(_SPARE_COLORS)
    ticks = list(groups.values())
    for i, run in enumerate(runs):
        name, color, marker = STYLES.get(run) or (run, next(spare, _MUTED), "o")
        rows = table[table["run"] == run].set_index(["bench", "group"])
        present = [(x, key) for x, key in enumerate(groups) if key in rows.index]
        offset = (i - (len(runs) - 1) / 2) * 0.2  # keeps error bars from hiding each other
        data = rows.loc[[key for _, key in present]]
        rate, low, high = (100 * data[c] for c in ("success_rate", "ci_low", "ci_high"))
        axes.errorbar(
            [x + offset for x, _ in present],
            rate,
            # Rounding can put a bound a hair past the rate at 0% or 100%; lengths can't be < 0.
            yerr=[(rate - low).clip(lower=0), (high - rate).clip(lower=0)],
            color=color,
            marker=marker,
            markersize=8,
            markeredgecolor="white",
            linestyle="-" if connect else "none",
            linewidth=2,
            elinewidth=1.5,
            label=name,
        )
    counts = table.drop_duplicates(["bench", "group"]).set_index(["bench", "group"])["n"]
    axes.set_xticks(
        range(len(ticks)),
        [f"{t}\nn={counts[k]}" if k in counts.index else t for k, t in groups.items()],
    )
    axes.set_xlim(-0.5, len(ticks) - 0.5)
    axes.tick_params(colors=_MUTED, length=0)
    axes.grid(axis="y", color=_GRID, linewidth=1)
    axes.set_axisbelow(True)
    axes.spines[["top", "right", "left"]].set_visible(False)
    axes.spines["bottom"].set_color(_GRID)
