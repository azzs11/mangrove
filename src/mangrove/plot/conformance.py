"""The conformance report's chart.

One horizontal stacked bar per tool and mode, counting cases by outcome. Agreement is a
recessive grey; the disagreement classes carry the colour, in their validated order. Every
segment wide enough is labelled with its count, and the legend names the classes, so identity
never rests on colour alone. The report's table holds the same numbers.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from mangrove.plot.palette import Mode

__all__ = ["OUTCOMES", "conformance_chart"]

OUTCOMES = ("agree", "D", "G", "N", "F", "E", "U", "oracle-limit")
# A segment narrower than this share of the axis cannot hold its count; the legend and the
# report table carry it instead.
MIN_LABELLED_SHARE = 0.04

NAMES = {
    "agree": "agree",
    "D": "D definition",
    "G": "G genericity",
    "N": "N numerical",
    "F": "F failure",
    "E": "E proven error",
    "U": "U unexplained",
    "oracle-limit": "oracle limit",
}


def conformance_chart(
    rows: Sequence[tuple[str, Mapping[str, int]]], mode: Mode, *, caption: str
) -> Figure:
    """``rows`` pairs a label ("TropicalNN.jl, exact") with outcome counts for that tool."""
    # A proven error takes the ink: the one thing in the chart that is certain and wrong.
    hues = dict(zip((o for o in OUTCOMES if o != "E"), (mode.agree, *mode.classes), strict=True))
    colours = {o: hues.get(o, mode.ink) for o in OUTCOMES}
    fig, ax = plt.subplots(figsize=(7.2, 0.5 * len(rows) + 1.6), facecolor=mode.surface)
    ax.set_facecolor(mode.surface)
    labels = [label for label, _ in rows]
    total = max((sum(c.values()) for _, c in rows), default=1)
    for y, (_, counts) in enumerate(rows):
        left = 0
        for outcome in OUTCOMES:
            n = counts.get(outcome, 0)
            if not n:
                continue
            colour = colours[outcome]
            # A 2 px surface-coloured edge separates neighbouring segments.
            ax.barh(y, n, left=left, height=0.56, color=colour, edgecolor=mode.surface, linewidth=2)
            if n / total >= MIN_LABELLED_SHARE:
                # Dark ink on grey and on yellow (F); white on every other class colour.
                ink = {"agree": mode.ink, "F": mode.on_yellow, "E": mode.surface}.get(
                    outcome, mode.on_fill
                )
                ax.text(left + n / 2, y, str(n), ha="center", va="center", color=ink, fontsize=8)
            left += n
    ax.set_yticks(range(len(rows)), labels, color=mode.ink)
    ax.invert_yaxis()
    ax.set_xlim(0, total)
    ax.set_xlabel("cases", color=mode.ink_secondary)
    ax.tick_params(colors=mode.ink_secondary, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(mode.baseline)
    ax.xaxis.grid(True, color=mode.hairline, linewidth=0.6)
    ax.set_axisbelow(True)
    # Matplotlib fills legend columns top to bottom; listing the entries column by column makes
    # the two rows read left to right in stacking order.
    ncol = (len(OUTCOMES) + 1) // 2
    order = [o for c in range(ncol) for o in OUTCOMES[c::ncol]]
    ax.legend(
        [Rectangle((0, 0), 1, 1, color=colours[o]) for o in order],
        [NAMES[o] for o in order],
        ncol=ncol,
        handlelength=1,
        columnspacing=1.2,
        frameon=False,
        fontsize=8,
        loc="lower left",
        bbox_to_anchor=(0, 1.02),
        labelcolor=mode.ink,
    )
    ax.set_title(
        "Outcome per case, by tool and mode", loc="left", color=mode.ink, fontsize=11, pad=34
    )
    fig.text(0.01, 0.01, caption, color=mode.ink_secondary, fontsize=7)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig
