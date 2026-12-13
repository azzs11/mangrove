"""Every change of the region structure while a two-input network's weights move in a straight
line.

Between two parameter vectors the weights are ``(1 - t) A + t B``. On a fixed activation pattern
each pre-activation is affine in ``x`` with coefficients polynomial in ``t``, of degree at most
the index of its layer. A region is a polygon, and a corner of it is the crossing of two such
lines ``p, q``. The value of a third line ``r`` there is ``det(p, q, r) / det(p, q)``, the
second determinant being 2 x 2.

**Why nothing is missed.** Take the structure at a time ``s``: each region with its edges in
order. Suppose that no ``det(p, q, r)``, over the corners ``(p, q)`` and other lines ``r`` of
each region, vanishes between ``s`` and ``t``.

1. Corners persist. The sides of the square are among the ``r``, so a corner stays in the square.
   If ``det(p, q)`` vanished, the bounded value of a side at the corner would have to be infinite.
2. Old regions persist with the same edges, and at each of their points at most two neurons are
   zero, transversally.
3. No region appears. Let ``u`` be the first time at which a new pattern has a limit point ``x``.
   Up to ``u`` the old regions cover the square, and by continuity they cover it at ``u``. So
   ``x`` lies in an old region, and by 2 every choice of sign for the neurons vanishing at ``x``
   belongs to an old region.

So the structure is constant up to the first root of those polynomials. `region_events` finds
that root from the left structure and the last root from the right one. If they are equal,
exactly one event time lies between. If not, it splits the interval between them and repeats.
Roots are isolated with Descartes' rule of signs and compared through the gcd of their
polynomials, never numerically.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction
from itertools import pairwise

import flint

from mangrove.network import ExactMLP, Pattern

__all__ = ["DegenerateMotionError", "Event", "Film", "region_events"]

type _Poly = flint.fmpq_poly
type _Line = tuple[_Poly, _Poly, _Poly]  # a x + b y + c, coefficients polynomial in t
type _Point = tuple[Fraction, Fraction]

_RESOLUTION = Fraction(1, 2**24)  # longest interval reported for an event
_SIDES = ((1, 0, 1), (-1, 0, 1), (0, 1, 1), (0, -1, 1))  # times the half width in the last entry


class DegenerateMotionError(ValueError):
    """Three lines meet, at a time where the argument above needs them not to."""


def _poly(*coefficients: Fraction | int) -> _Poly:
    return flint.fmpq_poly(
        [flint.fmpq(Fraction(c).numerator, Fraction(c).denominator) for c in coefficients]
    )


def _at(p: _Poly, t: Fraction) -> Fraction:
    v = p(flint.fmpq(t.numerator, t.denominator))
    return Fraction(int(v.p), int(v.q))


def _det(p: _Line, q: _Line, r: _Line) -> _Poly:
    return (
        p[0] * (q[1] * r[2] - q[2] * r[1])
        - p[1] * (q[0] * r[2] - q[2] * r[0])
        + p[2] * (q[0] * r[1] - q[1] * r[0])
    )


# Roots ------------------------------------------------------------------------------------------


def _variations(p: _Poly, lo: Fraction, hi: Fraction) -> int:
    """Descartes' bound on the roots in the open interval; exact when it is 0 or 1."""
    q = p(_poly(lo, hi - lo))  # (0, 1) in the new variable
    reverse = flint.fmpq_poly(list(reversed([q[i] for i in range(p.degree() + 1)])))
    signs = [c > 0 for c in reverse(_poly(1, 1)).coeffs() if c != 0]
    return sum(a != b for a, b in pairwise(signs))


@dataclass(slots=True)
class _Root:
    """The only root of a squarefree polynomial in ``(lo, hi)``, or ``lo`` itself if they agree."""

    poly: _Poly
    lo: Fraction
    hi: Fraction

    def halve(self) -> None:
        if self.lo == self.hi:
            return
        mid = (self.lo + self.hi) / 2
        if _at(self.poly, mid) == 0:
            self.lo = self.hi = mid
        elif _variations(self.poly, self.lo, mid) % 2:
            self.hi = mid
        else:
            self.lo = mid


def _squarefree(p: _Poly) -> _Poly:
    return p // p.gcd(p.derivative()) if p.degree() > 0 else p


def _extreme_root(p: _Poly, lo: Fraction, hi: Fraction, *, last: bool) -> _Root | None:
    """The first (or last) root in the open interval."""
    if _variations(p, lo, hi) == 0:
        return None
    p = _squarefree(p)

    def search(a: Fraction, b: Fraction) -> _Root | None:
        n = _variations(p, a, b)
        if n <= 1:
            return _Root(p, a, b) if n else None
        mid = (a + b) / 2
        halves = [(mid, b), (a, mid)] if last else [(a, mid), (mid, b)]
        near = search(*halves[0])
        if near is not None:
            return near
        return _Root(p, mid, mid) if _at(p, mid) == 0 else search(*halves[1])

    return search(lo, hi)


def _compare(a: _Root, b: _Root) -> int:
    """-1, 0 or 1. Equal roots show up in the gcd and different ones separate, so this ends."""
    common = a.poly.gcd(b.poly)
    while True:
        lo, hi = max(a.lo, b.lo), min(a.hi, b.hi)
        if a.lo == a.hi and b.lo == b.hi:
            return (a.lo > b.lo) - (a.lo < b.lo)
        if a.lo == a.hi or b.lo == b.hi:
            exact, other = (a, b) if a.lo == a.hi else (b, a)
            if other.lo < exact.lo < other.hi and _at(other.poly, exact.lo) == 0:
                return 0
        elif lo < hi and common.degree() > 0 and _variations(common, lo, hi) % 2:
            return 0
        if a.hi <= b.lo:
            return -1
        if b.hi <= a.lo:
            return 1
        a.halve()
        b.halve()


# Structure at one time --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Cell:
    pattern: Pattern
    corners: tuple[_Point, ...]
    edges: tuple[int, ...]  # edges[i] joins corners[i] to corners[i + 1]; indices into `lines`
    lines: tuple[_Line, ...]  # the four sides, then every neuron, for this pattern


def _clip(
    corners: list[_Point], edges: list[int], values: list[Fraction], label: int, sign: int
) -> tuple[list[_Point], list[int]]:
    """The part of a convex polygon where ``sign * value > 0``, for a line missing its corners."""
    points: list[_Point] = []
    labels: list[int] = []
    n = len(corners)
    for i in range(n):
        (p, u), (q, v) = (corners[i], values[i]), (corners[(i + 1) % n], values[(i + 1) % n])
        if u * sign > 0:
            points.append(p)
            labels.append(edges[i])
        if (u > 0) != (v > 0):
            s = u / (u - v)
            points.append((p[0] + s * (q[0] - p[0]), p[1] + s * (q[1] - p[1])))
            labels.append(label if u * sign > 0 else edges[i])
    return points, labels


class _Motion:
    def __init__(self, a: ExactMLP, b: ExactMLP, half_width: Fraction) -> None:
        shapes = [[(x.in_dim, x.out_dim) for x in net.layers] for net in (a, b)]
        if shapes[0] != shapes[1]:
            raise ValueError("the two networks must have the same architecture")
        if a.input_dim != 2:  # noqa: PLR2004 (the argument is about polygons)
            raise ValueError(
                "events are tracked for networks with two inputs; restrict the network first"
            )
        self.half_width = half_width
        self.layers = [
            [
                [_poly(u, v - u) for u, v in zip((*wa, ca), (*wb, cb), strict=True)]
                for wa, wb, ca, cb in zip(
                    x.weight.rows(),
                    y.weight.rows(),
                    x.bias.column_values(),
                    y.bias.column_values(),
                    strict=True,
                )
            ]
            for x, y in zip(a.layers[:-1], b.layers[:-1], strict=True)
        ]
        self.sides: tuple[_Line, ...] = tuple(
            (_poly(p), _poly(q), _poly(r * half_width)) for p, q, r in _SIDES
        )

    def structure(self, t: Fraction) -> tuple[_Cell, ...]:
        h = self.half_width
        zero, one = _poly(0), _poly(1)
        inputs: list[_Line] = [(one, zero, zero), (zero, one, zero)]
        cells: list[_Cell] = []
        # Counterclockwise from the lower left; the edges lie on y = -h, x = h, y = h, x = -h.
        square = [(-h, -h), (h, -h), (h, h), (-h, h)]

        def visit(  # noqa: PLR0913, PLR0917 (the state of one branch)
            k: int,
            z: list[_Line],
            corners: list[_Point],
            edges: list[int],
            lines: list[_Line],
            pattern: Pattern,
        ) -> None:
            if k == len(self.layers):
                cells.append(_Cell(pattern, tuple(corners), tuple(edges), tuple(lines)))
                return
            rows: list[_Line] = []
            for *w, bias in self.layers[k]:
                u, v, c0 = (
                    sum((wi * zi[m] for wi, zi in zip(w, z, strict=True)), zero) for m in range(3)
                )
                rows.append((u, v, c0 + bias))
            parts: list[tuple[list[_Point], list[int], tuple[bool, ...]]] = [(corners, edges, ())]
            for j, line in enumerate(rows):
                a, b, c = (_at(p, t) for p in line)
                after: list[tuple[list[_Point], list[int], tuple[bool, ...]]] = []
                for points, labels, bits in parts:
                    values = [a * x + b * y + c for x, y in points]
                    if any(v == 0 for v in values):
                        raise DegenerateMotionError(
                            f"a neuron is zero at a corner of a region at t = {t}"
                        )
                    for sign in (1, -1):
                        if all(v * sign > 0 for v in values):
                            after.append((points, labels, (*bits, sign > 0)))
                        elif any(v * sign > 0 for v in values):
                            cut = _clip(points, labels, values, len(lines) + j, sign)
                            after.append((*cut, (*bits, sign > 0)))
                parts = after
            for points, labels, bits in parts:
                kept = [r if on else (zero, zero, zero) for r, on in zip(rows, bits, strict=True)]
                visit(k + 1, kept, points, labels, [*lines, *rows], (*pattern, bits))

        visit(0, inputs, square, [2, 1, 3, 0], list(self.sides), ())
        return tuple(cells)

    @staticmethod
    def conditions(cells: tuple[_Cell, ...]) -> Iterator[_Poly]:
        """The polynomials whose signs keep this structure in place."""
        seen: set[tuple[str, ...]] = set()
        for cell in cells:
            for i, q in enumerate(cell.edges):
                p = cell.edges[i - 1]
                for r, line in enumerate(cell.lines):
                    if r in (p, q):
                        continue
                    d = _det(cell.lines[p], cell.lines[q], line)
                    if d.degree() < 0:
                        raise DegenerateMotionError("three lines of one region meet at every time")
                    if d.degree() == 0:
                        continue
                    key = tuple(map(str, d.coeffs()))
                    if key not in seen:
                        seen.add(key)
                        yield d


# Events -----------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Event:
    """One moment at which regions appear or vanish, the only one in ``(after, before)``.

    The interval is at most ``2^-24`` long. ``after == before`` when the moment is a rational number
    that was met exactly.
    """

    after: Fraction
    before: Fraction
    born: frozenset[Pattern]
    died: frozenset[Pattern]


@dataclass(frozen=True, slots=True)
class Film:
    """The activation regions at the start and every later change, in order of time."""

    start: frozenset[Pattern]
    end: frozenset[Pattern]
    events: tuple[Event, ...]

    @property
    def counts(self) -> tuple[int, ...]:
        """The number of regions before the first event and after each one."""
        out = [len(self.start)]
        for e in self.events:
            out.append(out[-1] + len(e.born) - len(e.died))
        return tuple(out)


def _patterns(cells: tuple[_Cell, ...]) -> frozenset[Pattern]:
    return frozenset(c.pattern for c in cells)


def region_events(start: ExactMLP, end: ExactMLP, half_width: Fraction = Fraction(1)) -> Film:
    """All times in ``(0, 1)`` at which the activation regions of ``(1 - t) start + t end`` change.

    Regions are counted by Definition 2 inside the square ``[-half_width, half_width]^2``.
    """
    motion = _Motion(start, end, Fraction(half_width))

    def edge_root(
        cells: tuple[_Cell, ...], lo: Fraction, hi: Fraction, *, last: bool
    ) -> _Root | None:
        best: _Root | None = None
        for p in motion.conditions(cells):
            # Only a root beyond the best one so far matters, so the search narrows as it goes.
            near, far = (best.lo, hi) if best and last else (lo, best.hi if best else hi)
            root = _extreme_root(p, near, far, last=last)
            if root is not None and (best is None or _compare(root, best) == (1 if last else -1)):
                best = root
        return best

    def between(a: _Root, b: _Root) -> tuple[Fraction, tuple[_Cell, ...]]:
        while a.hi >= b.lo:
            a.halve()
            b.halve()
        k = 2
        while True:  # a degenerate structure is possible only at finitely many times
            t = a.hi + (b.lo - a.hi) / k
            try:
                return t, motion.structure(t)
            except DegenerateMotionError:
                k += 1

    events: list[Event] = []
    first, final = motion.structure(Fraction(0)), motion.structure(Fraction(1))
    todo = [(Fraction(0), first, Fraction(1), final)]
    while todo:
        lo, left, hi, right = todo.pop()
        a = edge_root(left, lo, hi, last=False)
        b = edge_root(right, lo, hi, last=True) if a else None
        order = _compare(a, b) if a and b else 1
        if a is None or b is None or order > 0:
            if _patterns(left) != _patterns(right):
                raise AssertionError("the structure changed without an event")
        elif order == 0:
            born, died = _patterns(right) - _patterns(left), _patterns(left) - _patterns(right)
            if born or died:
                while a.hi - a.lo > _RESOLUTION:
                    a.halve()
                events.append(Event(a.lo, a.hi, born, died))
        else:
            t, cells = between(a, b)
            todo += [(t, cells, hi, right), (lo, left, t, cells)]  # earlier half next
    return Film(_patterns(first), _patterns(final), tuple(events))
