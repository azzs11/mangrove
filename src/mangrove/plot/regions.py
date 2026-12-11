"""The region figure of decision 007: a network's linear regions on a square, drawn exactly.

Edges carry the definitions. Two neighbouring activation regions either compute different affine
maps, and the edge between them is a crease of the function, or they compute the same map, and
the edge is a *phantom*: the activation pattern changes there but the function does not. Phantom
edges separate regions that Definition 2 counts apart and Definition 4 counts as one piece, so
the figure shows where the two counts differ rather than only by how much.

All geometry here is exact. The only floating-point step is the fill, which samples the network
output on a pixel grid for display.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from mangrove.network import ExactMLP, Pattern
from mangrove.plot.palette import Mode
from mangrove.polyhedra import Constraint, closure, vertices
from mangrove.regions import AffineMap, Domain, Region, enumerate_regions, function_pieces

__all__ = [
    "Edge",
    "PhantomAudit",
    "RegionGeometry",
    "phantom_audit",
    "region_figure",
    "region_geometry",
]

type Point = tuple[Fraction, Fraction]
EdgeKind = Literal["crease", "phantom"]

# A probe across an edge moves this fraction of the edge's length off its midpoint. If it lands
# in no full-dimensional region (a sliver thinner than that), it is halved, up to PROBE_TRIES.
PROBE_STEP = Fraction(1, 2**20)
PROBE_TRIES = 20


@dataclass(frozen=True, slots=True)
class Edge:
    """An edge between two activation regions, with the regions' patterns and output maps."""

    p: Point
    q: Point
    kind: EdgeKind
    sides: tuple[Pattern, Pattern]
    maps: tuple[AffineMap, AffineMap]


@dataclass(frozen=True, slots=True)
class RegionGeometry:
    """Exact geometry of a two-input network's regions on the square ``[-h, h]^2``.

    ``polygons`` lists each full-dimensional activation region's vertices in counter-clockwise
    order, with its activation pattern, its exact output map and the index of the Definition 4
    piece it belongs to, all in the same order. ``edges`` holds every edge between two regions
    once. ``boundary`` holds the decision boundary ``f = 0`` as one segment per region it crosses
    (single-output networks only).
    """

    half_width: Fraction
    polygons: tuple[tuple[Point, ...], ...]
    patterns: tuple[Pattern, ...]
    maps: tuple[AffineMap, ...]
    piece_of: tuple[int, ...]
    edges: tuple[Edge, ...]
    boundary: tuple[tuple[Point, Point], ...]
    activation_regions: int
    pieces: int


def _ccw(points: Sequence[tuple[Fraction, ...]]) -> tuple[Point, ...]:
    # The polygon is convex, so sorting by angle about its centroid orders it; the angle is
    # only a sort key, and the points themselves stay exact.
    cx = sum(float(p[0]) for p in points) / len(points)
    cy = sum(float(p[1]) for p in points) / len(points)
    ordered = sorted(points, key=lambda p: math.atan2(float(p[1]) - cy, float(p[0]) - cx))
    return tuple((p[0], p[1]) for p in ordered)


def _inside(p: Point, h: Fraction) -> bool:
    return -h < p[0] < h and -h < p[1] < h


def _neighbour(
    net: ExactMLP, maps: dict[Pattern, AffineMap], p: Point, q: Point, h: Fraction
) -> Pattern | None:
    """The activation pattern just across the edge ``p → q`` of a counter-clockwise polygon.

    Across the relative interior of a facet exactly one neuron changes sign (any other neuron
    vanishing there would make the point a vertex), so the region on the other side is the same
    along the whole facet and one probe at the midpoint identifies it. ``None`` if the edge lies
    on the square's boundary.
    """
    mid = ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2)
    normal = (q[1] - p[1], p[0] - q[0])  # outward for counter-clockwise order, length |pq|
    step = PROBE_STEP
    for _ in range(PROBE_TRIES):
        probe = (mid[0] + step * normal[0], mid[1] + step * normal[1])
        if not _inside(probe, h):
            return None
        pattern = net.activation_pattern(probe)
        if pattern in maps:
            return pattern
        step /= 2
    return None


def _zero_segment(region: Region, domain: Domain) -> tuple[Point, Point] | None:
    """The part of ``f = 0`` inside a region, where ``f`` is affine, as a segment."""
    (a,), (c,) = region.affine_map
    if not any(a):
        return None  # f is constant here: either no boundary, or the region lies inside it
    on_zero = (Constraint(a, c, strict=False), Constraint(tuple(-v for v in a), -c, strict=False))
    cons = (*closure(region.constraints), *domain.constraints, *on_zero)
    ends = [(v[0], v[1]) for v in vertices(cons, 2)]
    return (ends[0], ends[1]) if len(ends) == 2 else None  # noqa: PLR2004 (a segment)


def region_geometry(
    net: ExactMLP, half_width: Fraction = Fraction(1), *, time_limit: float | None = None
) -> RegionGeometry:
    if net.input_dim != 2:  # noqa: PLR2004 (a plane figure)
        raise ValueError("the region figure needs a network with two inputs; restrict it first")
    h = Fraction(half_width)
    domain = Domain.box(2, -h, h)
    enum = enumerate_regions(net, domain, lower_dimensional=False, time_limit=time_limit)
    full = enum.full_dimensional
    maps: dict[Pattern, AffineMap] = {r.pattern: r.affine_map for r in full}

    polygons: list[tuple[Point, ...]] = []
    edges: dict[frozenset[Point], Edge] = {}
    for region in full:
        polygon = _ccw(vertices((*closure(region.constraints), *domain.constraints), 2))
        polygons.append(polygon)
        for p, q in zip(polygon, polygon[1:] + polygon[:1], strict=True):
            other = _neighbour(net, maps, p, q, h)
            if other is None:
                continue
            kind: EdgeKind = "phantom" if maps[other] == region.affine_map else "crease"
            key = frozenset((p, q))
            # Drawn from both sides; a crease seen from either side wins.
            if key not in edges or kind == "crease":
                sides = (region.pattern, other)
                edges[key] = Edge(p, q, kind, sides, (region.affine_map, maps[other]))

    boundary: list[tuple[Point, Point]] = []
    if net.output_dim == 1:
        for region in full:
            segment = _zero_segment(region, domain)
            if segment is not None:
                boundary.append(segment)

    piece_of = [0] * len(full)
    pieces = function_pieces(enum).open_connected
    for k, piece in enumerate(pieces):
        for i in piece.regions:
            piece_of[i] = k

    return RegionGeometry(
        half_width=h,
        polygons=tuple(polygons),
        patterns=tuple(r.pattern for r in full),
        maps=tuple(r.affine_map for r in full),
        piece_of=tuple(piece_of),
        edges=tuple(edges.values()),
        boundary=tuple(boundary),
        activation_regions=len(full),
        pieces=len(pieces),
    )


@dataclass(frozen=True, slots=True)
class PhantomAudit:
    """How many sides of phantom edges have a flat output and a fully inactive later layer."""

    sides: int
    flat: int
    dead_layer: int


def phantom_audit(geometry: RegionGeometry) -> PhantomAudit:
    """Check every phantom edge against the dead-layer explanation.

    Let neuron j of layer l flip across an edge while every other neuron keeps its sign. The two
    output maps then differ by g_j z_j(x), where z_j is j's pre-activation and g_j the gain from j
    to the output through the active neurons of layers l+1, ...: a product of weight matrices
    restricted to active rows. The edge is a phantom exactly when g_j = 0. In a dense network
    with no zero weights, j feeds every neuron of layer l+1, so g_j = 0 without exact
    cancellation needs some later layer to be entirely inactive, and then the output is constant
    on both sides. This counts how often that holds; a side that is not flat or has no dead layer
    is a phantom from exact cancellation, which generic weights make unlikely.
    """
    sides = flat = dead = 0
    for edge in geometry.edges:
        if edge.kind != "phantom":
            continue
        a, b = edge.sides
        # The layer of the neuron that flips: the first layer where the two patterns differ.
        layer = next(i for i, (u, v) in enumerate(zip(a, b, strict=True)) if u != v)
        for pattern, (linear, _) in zip(edge.sides, edge.maps, strict=True):
            sides += 1
            flat += not any(any(row) for row in linear)
            dead += any(not any(later) for later in pattern[layer + 1 :])
    return PhantomAudit(sides, flat, dead)


def _float_forward(net: ExactMLP, x: np.ndarray) -> np.ndarray:
    """The network in float64, for the display fill only."""
    h = x
    for k, layer in enumerate(net.layers):
        w = np.array([[float(v) for v in row] for row in layer.weight.rows()])
        b = np.array([float(v) for v in layer.bias.column_values()])
        h = h @ w.T + b
        if k < len(net.layers) - 1:
            h = np.maximum(h, 0.0)
    return h


def region_figure(  # noqa: PLR0913 (three of these are keyword-only display options)
    net: ExactMLP,
    geometry: RegionGeometry,
    mode: Mode,
    *,
    caption: str,
    pixels: int = 600,
    points: tuple[np.ndarray, np.ndarray] | None = None,
) -> Figure:
    """Draw ``geometry`` over the network's output on the diverging scale of decision 007.

    ``points`` optionally overlays labelled data, ``(x, y)`` with ``y`` in {0, 1}: class 1 as
    filled dots and class 0 as hollow ones, both in ink, so the fill alone carries colour.
    """
    h = float(geometry.half_width)
    grid = np.linspace(-h, h, pixels)
    xx, yy = np.meshgrid(grid, grid)
    f = _float_forward(net, np.column_stack([xx.ravel(), yy.ravel()]))[:, 0].reshape(xx.shape)
    bound = float(np.max(np.abs(f))) or 1.0
    cmap = LinearSegmentedColormap.from_list("mangrove-diverging", list(mode.diverging))

    fig, ax = plt.subplots(figsize=(5.6, 6.2), facecolor=mode.surface)
    ax.set_facecolor(mode.surface)
    image = ax.imshow(
        f,
        extent=(-h, h, -h, h),
        origin="lower",
        cmap=cmap,
        norm=TwoSlopeNorm(vcenter=0.0, vmin=-bound, vmax=bound),
        interpolation="nearest",
        rasterized=True,
    )

    def draw(p: Point, q: Point, **style: object) -> None:
        ax.plot([float(p[0]), float(q[0])], [float(p[1]), float(q[1])], **style)  # type: ignore[arg-type]

    # 1 px = 0.75 pt at 96 dpi. Phantoms first, so creases and the boundary sit on top.
    phantom = {"color": mode.ink_secondary, "linewidth": 0.75, "linestyle": (0, (3, 2))}
    crease = {"color": mode.ink, "alpha": 0.6, "linewidth": 0.75}
    decision = {"color": mode.ink, "linewidth": 1.5, "solid_capstyle": "round"}
    for edge in geometry.edges:
        if edge.kind == "phantom":
            draw(edge.p, edge.q, **phantom)
    for edge in geometry.edges:
        if edge.kind == "crease":
            draw(edge.p, edge.q, **crease)
    for p, q in geometry.boundary:
        draw(p, q, **decision)
    if points is not None:
        x, y = points
        on = y.astype(bool)
        dot = {"s": 9, "linewidths": 0.6, "edgecolors": mode.ink, "zorder": 3}
        ax.scatter(x[on, 0], x[on, 1], c=mode.ink, **dot)  # type: ignore[arg-type]
        ax.scatter(x[~on, 0], x[~on, 1], c=mode.surface, **dot)  # type: ignore[arg-type]

    ax.set_xlim(-h, h)
    ax.set_ylim(-h, h)
    ax.set_aspect("equal")
    ax.set_xlabel("$x_1$", color=mode.ink_secondary)
    ax.set_ylabel("$x_2$", color=mode.ink_secondary)
    ax.tick_params(colors=mode.ink_secondary, length=0, labelsize=8)
    for spine in ax.spines.values():
        spine.set_color(mode.baseline)

    n_phantom = sum(e.kind == "phantom" for e in geometry.edges)
    n_crease = len(geometry.edges) - n_phantom
    handles = [
        Line2D([], [], **decision),  # type: ignore[arg-type]
        Line2D([], [], **crease),  # type: ignore[arg-type]
        Line2D([], [], **phantom),  # type: ignore[arg-type]
    ]
    labels = [
        "decision boundary  f = 0",
        f"crease: the affine map changes ({n_crease})",
        f"phantom: only the activation pattern changes ({n_phantom})",
    ]
    ax.legend(
        handles,
        labels,
        loc="lower left",
        bbox_to_anchor=(0, 1.01),
        frameon=False,
        fontsize=8,
        labelcolor=mode.ink,
    )
    ax.set_title(
        "Linear regions and decision boundary", loc="left", color=mode.ink, fontsize=11, pad=58
    )
    bar = fig.colorbar(image, ax=ax, orientation="horizontal", fraction=0.04, pad=0.1)
    bar.set_label("network output f(x)", color=mode.ink_secondary, fontsize=8)
    bar.ax.tick_params(colors=mode.ink_secondary, length=0, labelsize=7)
    bar.outline.set_visible(False)
    counts = (
        f"{geometry.activation_regions} activation regions (Def. 2), "
        f"{geometry.pieces} pieces (Def. 4)"
    )
    fig.text(0.02, -0.01, f"{counts}. {caption}", color=mode.ink_secondary, fontsize=7)
    return fig
