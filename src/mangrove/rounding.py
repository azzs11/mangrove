"""Rounded weights and the exact area on which a network and its rounded copy disagree.

The protocol is docs/study/rounding.md. Two facts make the area exact:

* A network with both sets of hidden neurons side by side, block-diagonal deeper layers and two
  outputs, has as activation regions the common refinement of the two networks' regions, and on
  each of them both outputs are affine. So inside one region the disagreement
  ``{f > 0, g ≤ 0} ∪ {f ≤ 0, g > 0}`` is two convex polygons, and its area is a rational number
  given by the shoelace formula on exact vertices.
* Rounded weights are integers times a float32 scale, so they are rationals and the rounded
  network is an ``ExactMLP`` like any other.

Lower-dimensional regions and the lines ``f = 0``, ``g = 0`` have no area, so closing an inequality
changes nothing, except where ``f`` or ``g`` is constant on a region; that case is decided by
its value.
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from typing import Literal

import numpy as np

from mangrove.exact import QMatrix
from mangrove.network import ExactMLP, Layer
from mangrove.polyhedra import Constraint, closure, vertices
from mangrove.regions import Domain, enumerate_regions

__all__ = ["disagreement_area", "polygon_area", "quantise", "side_by_side"]

type Point = tuple[Fraction, Fraction]


def _float32(x: Fraction) -> Fraction:
    return Fraction(float(np.float32(float(x))))


def quantise(net: ExactMLP, bits: int) -> ExactMLP:
    """Symmetric round-to-nearest with one scale per output channel; biases kept.

    For row ``i`` the scale is ``s = max_j |w_ij| / (2^(bits-1) - 1)``, rounded to float32 as a
    deployed scale would be, and ``w_ij`` becomes ``s · round(w_ij / s)``, ties to even (Nagel et
    al., arXiv 2106.08295, Sec. 2). The division and rounding are exact, so the result does not
    depend on floating point. A row of zeros stays zero.
    """
    if bits < 2:  # noqa: PLR2004 (one bit leaves no symmetric non-zero level)
        raise ValueError("need at least 2 bits")
    levels = 2 ** (bits - 1) - 1
    layers = []
    for layer in net.layers:
        rows = []
        for row in layer.weight.rows():
            top = max(abs(v) for v in row)
            if top == 0:
                rows.append(list(row))
                continue
            s = _float32(top / levels)
            rows.append([s * round(v / s) for v in row])  # round() on Fraction: ties to even
        layers.append(Layer(QMatrix(rows), layer.bias))
    return ExactMLP(tuple(layers))


def _block(a: QMatrix, b: QMatrix) -> QMatrix:
    ra, rb = a.rows(), b.rows()
    wa, wb = len(ra[0]), len(rb[0])
    zero = Fraction(0)
    return QMatrix([*([*r, *[zero] * wb] for r in ra), *([*[zero] * wa, *r] for r in rb)])


def side_by_side(a: ExactMLP, b: ExactMLP) -> ExactMLP:
    """One network computing ``(a(x), b(x))``; its regions refine those of ``a`` and of ``b``.

    The first layer stacks both first layers (they read the same input); later layers are block
    diagonal, so no neuron of one network reads a neuron of the other.
    """
    if len(a.layers) != len(b.layers) or a.layers[0].in_dim != b.layers[0].in_dim:
        raise ValueError("the two networks must have the same depth and input")
    first_a, first_b = a.layers[0], b.layers[0]
    layers = [
        Layer(
            QMatrix([*first_a.weight.rows(), *first_b.weight.rows()]),
            QMatrix([*first_a.bias.rows(), *first_b.bias.rows()]),
        )
    ]
    for la, lb in zip(a.layers[1:], b.layers[1:], strict=True):
        layers.append(
            Layer(_block(la.weight, lb.weight), QMatrix([*la.bias.rows(), *lb.bias.rows()]))
        )
    return ExactMLP(tuple(layers))


def _hull(points: Sequence[tuple[Fraction, ...]]) -> list[Point]:
    """Convex hull in counter-clockwise order (Andrew's monotone chain), exactly."""
    pts = sorted({(p[0], p[1]) for p in points})
    if len(pts) < 3:  # noqa: PLR2004
        return pts

    def cross(o: Point, p: Point, q: Point) -> Fraction:
        return (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0])

    lower: list[Point] = []
    upper: list[Point] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:  # noqa: PLR2004
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:  # noqa: PLR2004
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def polygon_area(constraints: Sequence[Constraint]) -> Fraction:
    """Area of the bounded closed polygon ``{x ∈ R^2 : constraints}``; 0 if it is thinner."""
    ring = _hull(vertices(constraints, 2))
    twice = sum(
        (p[0] * q[1] - q[0] * p[1] for p, q in zip(ring, ring[1:] + ring[:1], strict=True)),
        Fraction(0),
    )
    return abs(twice) / 2


def _side(
    a: Sequence[Fraction], c: Fraction, *, positive: bool
) -> Constraint | Literal[False] | None:
    """``{a·x + c > 0}`` (or ``≤ 0``) up to a set of zero area: a closed half-plane, ``None`` for
    the whole plane, or ``False`` for nothing.

    A non-constant affine function vanishes on a line only, so closing the strict inequality
    changes no area. A constant one, such as the output on a region where a ReLU output layer
    is dead, must be decided by its value: closing ``0 > 0`` to ``0 ≥ 0`` would count the whole
    region.
    """
    if any(a):
        sign = 1 if positive else -1
        return Constraint(tuple(sign * v for v in a), sign * c, strict=False)
    return None if (c > 0) == positive else False


def disagreement_area(
    a: ExactMLP,
    b: ExactMLP,
    half_width: Fraction = Fraction(1),
    *,
    max_regions: int | None = None,
    time_limit: float | None = None,
) -> Fraction:
    """Exact area of ``{x ∈ [-h, h]^2 : a(x) > 0 and b(x) ≤ 0, or a(x) ≤ 0 and b(x) > 0}``.

    Raises :class:`~mangrove.regions.TractabilityLimit` past ``max_regions`` or ``time_limit``.
    """
    if a.layers[0].in_dim != 2:  # noqa: PLR2004
        raise ValueError("areas are computed for networks with two inputs")
    if a.layers[-1].out_dim != 1 or b.layers[-1].out_dim != 1:
        raise ValueError("each network needs one output")
    domain = Domain.box(2, -half_width, half_width)
    enum = enumerate_regions(
        side_by_side(a, b),
        domain,
        lower_dimensional=False,
        max_regions=max_regions,
        time_limit=time_limit,
    )
    total = Fraction(0)
    for region in enum.full_dimensional:
        (fa, fb), (ca, cb) = region.affine_map
        base = (*closure(region.constraints), *domain.constraints)
        for pos, nonpos in (((fa, ca), (fb, cb)), ((fb, cb), (fa, ca))):
            p, q = _side(*pos, positive=True), _side(*nonpos, positive=False)
            if p is False or q is False:
                continue
            extra = [c for c in (p, q) if c is not None]
            total += polygon_area((*base, *extra))
    return total
