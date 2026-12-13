"""A tropical polynomial in two variables next to its dual, after decision 007.

Left, the Newton polygon with its dual subdivision; right, the tropical curve where the polynomial
bends. Vertices on the left are the regions on the right, cells are vertices, and edges are edges,
turned by a right angle. One cell and its vertex are marked in the same colour as a guide.

The geometry is exact; only the coordinates handed to matplotlib are rounded.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from mangrove.dual import DualCell, DualSubdivision, convex_ring, dual_subdivision, planar_edges
from mangrove.plot.palette import Mode
from mangrove.tropical import TropicalPolynomial

__all__ = ["tropical_figure"]


@dataclass(frozen=True, slots=True)
class _Row:
    name: str
    sub: DualSubdivision
    guide: DualCell | None


def _style(ax: Axes, mode: Mode, title: str, labels: tuple[str, str]) -> None:
    ax.set_facecolor(mode.surface)
    ax.set_title(title, loc="left", color=mode.ink, fontsize=9)
    ax.set_xlabel(labels[0], color=mode.ink_secondary, fontsize=8)
    ax.set_ylabel(labels[1], color=mode.ink_secondary, fontsize=8)
    ax.tick_params(colors=mode.ink_secondary, length=0, labelsize=7)
    for spine in ax.spines.values():
        spine.set_color(mode.baseline)


def _guide(sub: DualSubdivision, h: Fraction) -> DualCell | None:
    """The cell with most monomials among those whose vertex is in view, the largest on a tie."""
    visible = [c for c in sub.cells if all(abs(v) < h for v in c.point)]

    def size(cell: DualCell) -> tuple[int, float]:
        ring = [(float(a[0]), float(a[1])) for a in convex_ring(cell.exponents)]
        area = sum(
            p[0] * q[1] - p[1] * q[0] for p, q in zip(ring, ring[1:] + ring[:1], strict=True)
        )
        return len(ring), area

    return max(visible, key=size, default=None)


def _draw_subdivision(ax: Axes, row: _Row, mode: Mode) -> None:
    sub = row.sub
    for cell in sub.cells:
        ring = np.array([[float(v) for v in a] for a in convex_ring(cell.exponents)])
        marked = cell is row.guide
        ax.fill(
            ring[:, 0],
            ring[:, 1],
            facecolor=mode.layers[0] if marked else mode.card,
            edgecolor=mode.ink,
            linewidth=0.6,
            zorder=2 if marked else 1,
        )
    ax.set_aspect("equal", adjustable="datalim")  # so dual edges are visibly perpendicular
    dots = np.array([[float(v) for v in a] for a in sub.polynomial.terms])
    ax.scatter(dots[:, 0], dots[:, 1], s=6, color=mode.ink, linewidths=0, zorder=3)
    _style(
        ax,
        mode,
        f"{row.name}: Newton polygon, {len(dots)} monomials, {len(sub.cells)} cells",
        ("exponent of $x_1$", "exponent of $x_2$"),
    )


def _draw_curve(ax: Axes, row: _Row, mode: Mode, h: Fraction) -> None:
    half = float(h)
    for edge in planar_edges(row.sub):
        start = np.array([float(v) for v in edge.start])
        step = np.array([float(v) for v in edge.direction])
        if edge.unbounded:  # far enough to leave the view from any start
            step *= (4 * half + 2 * np.abs(start).max()) / np.abs(step).max()
        end = start + step
        ax.plot([start[0], end[0]], [start[1], end[1]], color=mode.ink, linewidth=0.75, zorder=1)
    if row.guide is not None:
        x, y = (float(v) for v in row.guide.point)
        ax.scatter([x], [y], s=56, color=mode.layers[0], edgecolors=mode.surface, zorder=3)
    ax.set_xlim(-half, half)
    ax.set_ylim(-half, half)
    ax.set_aspect("equal")
    _style(ax, mode, f"{row.name}: tropical curve", ("$x_1$", "$x_2$"))


def tropical_figure(
    parts: tuple[tuple[str, TropicalPolynomial], ...],
    mode: Mode,
    *,
    caption: str,
    half_width: Fraction = Fraction(1),
) -> Figure:
    """One row per named polynomial, usually the ``F`` and ``G`` of an irredundant form."""
    fig, axes = plt.subplots(
        len(parts),
        2,
        figsize=(8.4, 4.1 * len(parts)),
        facecolor=mode.surface,
        squeeze=False,
        layout="constrained",
    )
    for (left, right), (name, poly) in zip(axes, parts, strict=True):
        sub = dual_subdivision(poly)
        row = _Row(name, sub, _guide(sub, half_width))
        _draw_subdivision(left, row, mode)
        _draw_curve(right, row, mode, half_width)
    note = "Blue: one cell and the vertex dual to it."
    fig.supxlabel(f"{note} {caption}", color=mode.ink_secondary, fontsize=7, x=0.01, ha="left")
    return fig
