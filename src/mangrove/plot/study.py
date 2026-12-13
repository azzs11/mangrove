"""Figures of the study (decision 007): small multiples, one axis each, at most three series.

Each figure is drawn from the numbers in the study report, whose tables hold the same values.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from mangrove.plot.palette import Mode

__all__ = ["Panel", "Series", "line_panels"]

type Floats = npt.NDArray[np.float64]

# Where step 0 is drawn on a logarithmic step axis that starts at step 1.
STEP_ZERO_AT = 0.4
# Curves with at most this many points show them.
MARKED_UP_TO = 7


@dataclass(frozen=True)
class Series:
    label: str
    slot: int  # index into the validated three-colour set; follows the entity, not its rank
    x: Sequence[float]
    y: Sequence[float]
    low: Sequence[float] | None = None
    high: Sequence[float] | None = None
    # Drawn last and dashed, a curve that coincides with another leaves both visible.
    dashed: bool = False


@dataclass(frozen=True)
class Panel:
    title: str
    ylabel: str
    series: tuple[Series, ...]


def _style(ax: Axes, mode: Mode) -> None:
    ax.set_facecolor(mode.surface)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(mode.baseline)
    ax.tick_params(colors=mode.ink_secondary, length=0, labelsize=8)
    ax.yaxis.grid(True, color=mode.hairline, linewidth=0.6)
    ax.set_axisbelow(True)


def line_panels(  # noqa: PLR0913 (figure options, all named at the call)
    panels: Sequence[Panel],
    mode: Mode,
    *,
    title: str,
    xlabel: str,
    caption: str,
    columns: int = 3,
    steps: bool = False,
    log_x: bool = True,
    share_y: bool = False,
) -> Figure:
    """Line charts with interval bands, one per panel, under one legend.

    With ``steps=True`` the x values are training steps, and step 0 gets its own place to the
    left of the logarithmic axis.
    """
    rows = -(-len(panels) // columns)
    fig, grid = plt.subplots(
        rows,
        columns,
        figsize=(3.1 * columns, 2.5 * rows + 1.1),
        facecolor=mode.surface,
        squeeze=False,
        sharey=share_y,
    )
    handles: dict[str, Line2D] = {}
    for ax, panel in zip(grid.flat, panels, strict=False):
        _style(ax, mode)
        for s in panel.series:
            x = [STEP_ZERO_AT if steps and v == 0 else v for v in s.x]
            colour = mode.layers[s.slot]
            if s.low is not None and s.high is not None:
                ax.fill_between(x, s.low, s.high, color=colour, alpha=0.15, linewidth=0)
            (line,) = ax.plot(
                x,
                s.y,
                color=colour,
                linewidth=2,
                linestyle=(0, (3, 2)) if s.dashed else "-",
                marker="o" if len(x) <= MARKED_UP_TO else None,
                markersize=5,
                clip_on=False,
            )
            handles.setdefault(s.label, line)
        if log_x:
            ax.set_xscale("log")
            ax.minorticks_off()
        if steps:
            ticks = [STEP_ZERO_AT, 1, 10, 100, 1_000, 10_000, 100_000]
            ax.set_xticks(ticks, ["0", "1", "10", "10²", "10³", "10⁴", "10⁵"])
        ax.set_ylim(bottom=0)
        ax.set_title(panel.title, loc="left", fontsize=9, color=mode.ink)
        ax.set_ylabel(panel.ylabel, fontsize=8, color=mode.ink_secondary)
        ax.set_xlabel(xlabel, fontsize=8, color=mode.ink_secondary)
    for ax in list(grid.flat)[len(panels) :]:
        ax.set_visible(False)
    height = fig.get_size_inches()[1]
    fig.text(0.01, 1 - 0.22 / height, title, fontsize=11, color=mode.ink, va="center")
    if len(handles) > 1:
        fig.legend(
            list(handles.values()),
            list(handles),
            loc="center left",
            bbox_to_anchor=(0.005, 1 - 0.5 / height),
            ncol=len(handles),
            frameon=False,
            fontsize=8,
            labelcolor=mode.ink,
        )
    fig.text(0.01, 0.08 / height, caption, fontsize=7, color=mode.ink_secondary)
    fig.tight_layout(rect=(0, 0.2 / height, 1, 1 - 0.65 / height))
    return fig
