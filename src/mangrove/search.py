"""Certified maxima by branch and bound, checked by ``checker/check_search.py``.

:func:`mangrove.certificate.certify_maximum` visits every activation region of the box. A maximum
does not need that: a sub-box on which a cheap upper bound is already at most ``M`` can be dismissed
whole, however many regions it holds. Here the box is bisected until every part is either dismissed
by such a bound or small enough for the exact tree.

**The bound.** Write a sub-box as ``x_k = lower_k + width_k t_k`` with ``t ∈ [0, 1]^n``. To bound a
neuron's input ``z`` from above, start from its formula in the previous layer's outputs and replace
them, layer by layer back to ``t``, by linear functions that can only raise the result: a neuron
that is always on or always off is replaced exactly; an undecided one, with ``z ∈ [l, u]`` and
``l < 0 < u``, by the chord ``s (z − l)``, ``s ≥ u / (u − l)``, where its coefficient is positive,
and by ``0`` or ``z`` where it is negative (``relu(z)`` is at least both). This is the backward
bound of CROWN and DeepPoly (Zhang et al., arXiv 1811.00866; Singh et al., POPL 2019). The change is
that coefficients are integers over ``2^bits``. They multiply outputs of ``relu`` or coordinates of
``t``, which are never negative, so rounding them up can only raise the function: the bound is
sound as computed, with no error analysis. A neuron that plain interval arithmetic already
decides skips the backward pass.

**Floating point** only steers: it ranks the parts and picks the cuts. Each dismissal is confirmed
in integers, and the certificate holds no bound at all; the checker computes them itself.

**What is exact.** ``M`` is the largest maximum found by the exact trees and the point where it is
reached is evaluated exactly, so the result is the same rational number as ``certify_maximum``'s.
"""

from __future__ import annotations

import heapq
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

import numpy as np

from mangrove.certificate import Objective, certify_maximum
from mangrove.exact import QMatrix
from mangrove.network import ExactMLP
from mangrove.regions import TractabilityLimit

__all__ = ["BITS", "ExceededError", "prove_at_most", "search_maximum", "upper_bound"]

BITS = 64  # fractional bits of the integer bounds
BATCH = 64  # parts bisected together; numpy is slow on one small box at a time
CLIMBERS = 32  # points of the starting climb
EXACT_BELOW = 2  # undecided neurons at which a part gets an exact tree instead of another cut
NARROWEST = 0.25  # an axis is cut only while its share is at least this much of the widest one's

type _Box = tuple[tuple[Fraction, ...], tuple[Fraction, ...]]
type _Ints = np.ndarray[Any, np.dtype[np.object_]]
type _Floats = np.ndarray[Any, np.dtype[np.float64]]


def _q(v: Fraction) -> str:
    return f"{v.numerator}/{v.denominator}"


type _Stage = tuple[list[list[Fraction]], list[Fraction]]


def _stages(net: ExactMLP, objective: Objective) -> list[_Stage]:
    """Weights and biases of the hidden layers, then of the objective as a function of the last
    hidden layer's outputs."""
    stages: list[_Stage] = [
        ([list(r) for r in la.weight.rows()], list(la.bias.column_values()))
        for la in net.layers[:-1]
    ]
    last = net.layers[-1]
    c = QMatrix([list(cs) for cs, _ in objective])
    bias = (c @ last.bias).column_values()
    stages.append(
        (
            [list(r) for r in (c @ last.weight).rows()],
            [b + d for b, (_, d) in zip(bias, objective, strict=True)],
        )
    )
    return stages


# --- The bound in integers ----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _IntStage:
    weight: _Ints  # times ``denominator``, as integers
    bias: _Ints
    denominator: int

    @classmethod
    def of(cls, weight: list[list[Fraction]], bias: list[Fraction]) -> _IntStage:
        d = math.lcm(
            *(v.denominator for row in weight for v in row), *(b.denominator for b in bias)
        )
        return cls(
            np.array([[int(v * d) for v in row] for row in weight], dtype=object),
            np.array([int(b * d) for b in bias], dtype=object),
            d,
        )


def _ceil(a: _Ints, b: int) -> _Ints:
    q: _Ints = -((-a) // b)
    return q


@dataclass(slots=True)
class _Ranges:
    """``low ≤ 2^bits z ≤ high`` for the neurons of one layer, and how ``relu`` is replaced."""

    low: _Ints
    high: _Ints
    chord: _Ints  # factor over 2^bits where the coefficient is positive
    lower: _Ints  # factor over 2^bits where it is negative

    @classmethod
    def of(cls, low: _Ints, high: _Ints, one: int) -> _Ranges:
        chord = np.empty(len(low), dtype=object)
        lower = np.empty(len(low), dtype=object)
        for i, (lo, hi) in enumerate(zip(low, high, strict=True)):
            if hi <= 0:
                chord[i] = lower[i] = 0
            elif lo >= 0:
                chord[i] = lower[i] = one
            else:
                chord[i] = -((-hi * one) // (hi - lo))
                lower[i] = one if hi > -lo else 0
        return cls(low, high, chord, lower)


def _from_above(
    stages: Sequence[_IntStage], ranges: Sequence[_Ranges], weight: _Ints, bias: _Ints, one: int
) -> _Ints:
    """Upper bounds, over ``one``, of the rows ``weight · outputs + bias`` of stage ``len(ranges)``.

    ``weight`` and ``bias`` carry that stage's denominator. ``stages[0]`` reads ``t`` directly.
    """
    d = stages[len(ranges)].denominator
    coefficient, constant = _ceil(weight * one, d), _ceil(bias * one, d)
    for stage, r in zip(reversed(stages[: len(ranges)]), reversed(ranges), strict=True):
        factor = np.where(coefficient > 0, r.chord, r.lower)
        moved = coefficient * factor  # coefficients of z, over one^2
        # The chord is s (z - l): its constant is -s l, and only undecided neurons have one.
        undecided = (r.low < 0) & (r.high > 0)
        shift = np.where((coefficient > 0) & undecided, -moved * r.low, 0).sum(axis=1)
        d = stage.denominator * one
        constant = constant + _ceil(shift, one * one) + _ceil(moved @ stage.bias, d)
        coefficient = _ceil(moved @ stage.weight, d)
    top: _Ints = constant + np.maximum(coefficient, 0).sum(axis=1)
    return top


def _int_bound(stages: Sequence[_Stage], fixed: Sequence[_IntStage], box: _Box, bits: int) -> int:
    """``2^bits`` times an upper bound of ``min_j h_j(f(x))`` on the box.

    ``fixed`` are the integer forms of ``stages``; only the first stage depends on the box.
    """
    one = 1 << bits
    lower, upper = box
    weight, bias = stages[0]
    first = _IntStage.of(
        [[w * (hi - lo) for w, lo, hi in zip(row, lower, upper, strict=True)] for row in weight],
        [
            sum((w * lo for w, lo in zip(row, lower, strict=True)), b)
            for row, b in zip(weight, bias, strict=True)
        ],
    )
    local = [first, *fixed[1:]]
    ranges: list[_Ranges] = []
    low: _Ints = np.zeros(len(lower), dtype=object)  # of the previous outputs; t to begin with
    high: _Ints = np.full(len(lower), one, dtype=object)
    for stage in local[:-1]:
        plus, minus = np.maximum(stage.weight, 0), np.minimum(stage.weight, 0)
        d = stage.denominator
        z_high = _ceil(plus @ high + minus @ low + stage.bias * one, d)
        z_low = (plus @ low + minus @ high + stage.bias * one) // d
        rows = np.flatnonzero((z_low < 0) & (z_high > 0))
        if len(rows):
            w, b = stage.weight[rows], stage.bias[rows]
            z_high[rows] = np.minimum(z_high[rows], _from_above(local, ranges, w, b, one))
            z_low[rows] = np.maximum(z_low[rows], -_from_above(local, ranges, -w, -b, one))
        ranges.append(_Ranges.of(z_low, z_high, one))
        low, high = np.maximum(z_low, 0), np.maximum(z_high, 0)
    last = local[-1]
    return int(min(_from_above(local, ranges, last.weight, last.bias, one)))


def upper_bound(
    net: ExactMLP,
    lower: Sequence[Fraction],
    upper: Sequence[Fraction],
    objective: Objective | None = None,
    *,
    bits: int = BITS,
) -> Fraction:
    """A proved upper bound of ``max_x min_j h_j(f(x))`` on a box, without enumerating regions."""
    stages = _stages(net, _default(net) if objective is None else objective)
    fixed = [_IntStage.of(*stage) for stage in stages]
    return Fraction(_int_bound(stages, fixed, (tuple(lower), tuple(upper)), bits), 1 << bits)


def _default(net: ExactMLP) -> Objective:
    return [(tuple(Fraction(int(k == 0)) for k in range(net.output_dim)), Fraction(0))]


# --- The same bound in floating point, for many boxes at once; it only steers the search ---------


@dataclass(slots=True)
class _Guide:
    stages: list[tuple[_Floats, _Floats]]

    @classmethod
    def of(cls, stages: Sequence[_Stage]) -> _Guide:
        return cls(
            [
                (np.array([[float(v) for v in r] for r in w]), np.array([float(v) for v in b]))
                for w, b in stages
            ]
        )

    def bound(self, lower: _Floats, upper: _Floats) -> tuple[_Floats, np.ndarray[Any, Any]]:
        """Upper bounds and numbers of undecided neurons for boxes given as (batch, n) arrays."""
        centre, radius = (lower + upper) / 2, (upper - lower) / 2
        ranges: list[tuple[_Floats, _Floats]] = []
        undecided = np.zeros(len(lower), dtype=np.int64)

        def from_above(weight: _Floats, bias: _Floats) -> _Floats:
            coefficient = np.broadcast_to(weight, (len(lower), *weight.shape))
            constant = np.broadcast_to(bias, (len(lower), len(bias)))
            for (w, b), (lo, hi) in zip(
                reversed(self.stages[: len(ranges)]), reversed(ranges), strict=True
            ):
                open_ = (lo < 0) & (hi > 0)
                on = (lo >= 0) & (hi > 0)
                chord = np.where(on, 1.0, np.where(open_, hi / np.where(open_, hi - lo, 1), 0.0))
                keep = np.where(on | (open_ & (hi > -lo)), 1.0, 0.0)
                plus, minus = np.maximum(coefficient, 0), np.minimum(coefficient, 0)
                shift = np.where(open_, -chord * lo, 0.0)
                constant = constant + (plus @ shift[:, :, None])[:, :, 0]
                z = plus * chord[:, None, :] + minus * keep[:, None, :]
                constant = constant + z @ b
                coefficient = z @ w
            return np.asarray(
                constant
                + (coefficient @ centre[:, :, None])[:, :, 0]
                + (np.abs(coefficient) @ radius[:, :, None])[:, :, 0]
            )

        for w, b in self.stages[:-1]:
            hi, lo = from_above(w, b), -from_above(-w, -b)
            undecided += ((lo < 0) & (hi > 0)).sum(axis=1)
            ranges.append((lo, hi))
        return from_above(*self.stages[-1]).min(axis=1), undecided

    def value(self, points: _Floats) -> _Floats:
        """Approximate objective at points given as a (batch, n) array."""
        h = points
        for w, b in self.stages[:-1]:
            h = np.maximum(h @ w.T + b, 0)
        w, b = self.stages[-1]
        return np.asarray((h @ w.T + b).min(axis=1))


class ExceededError(ValueError):
    """A point of the box where the objective is above the bound that was to be proved."""

    def __init__(self, point: tuple[Fraction, ...], value: Fraction) -> None:
        super().__init__(f"the objective reaches {float(value):.6g} on the box")
        self.point = point
        self.value = value


# --- The search ---------------------------------------------------------------------------------


@dataclass(slots=True)
class _Part:
    """A node of the bisection: cut in two, proved by an exact tree, or dismissed by its bound."""

    box: _Box
    bound: float
    undecided: int
    cut: tuple[int, Fraction, _Part, _Part] | None = None
    tree: dict[str, Any] | None = None


@dataclass(slots=True)
class _Search:
    net: ExactMLP
    objective: Objective
    stages: list[_Stage]
    fixed: list[_IntStage]
    guide: _Guide
    box: _Box
    sides: _Floats  # the whole box's side lengths
    deadline: float | None
    at_most: Fraction | None  # the bound to prove, or None to find the maximum
    best: Fraction
    point: tuple[Fraction, ...]
    ties: int = 0
    queue: list[tuple[float, int, _Part]] = field(default_factory=list)

    def value(self, x: Sequence[Fraction]) -> Fraction:
        y = self.net(x)
        return min(sum((c * v for c, v in zip(cs, y, strict=True)), d) for cs, d in self.objective)

    def push(self, part: _Part) -> None:
        self.ties += 1
        heapq.heappush(self.queue, (-part.bound, self.ties, part))

    def offer(self, value: Fraction, point: Sequence[Fraction]) -> None:
        if value > self.best:
            self.best, self.point = value, tuple(point)
        if self.at_most is not None and value > self.at_most:
            raise ExceededError(tuple(point), value)

    @property
    def level(self) -> Fraction:
        """A part whose bound is at most this has nothing left to show."""
        return self.best if self.at_most is None else self.at_most

    def check_time(self) -> None:
        if self.deadline is not None and time.monotonic() > self.deadline:
            raise TractabilityLimit("time limit reached")

    def dismissed(self, part: _Part) -> bool:
        bound = _int_bound(self.stages, self.fixed, part.box, BITS)
        return bound <= self.level * (1 << BITS)

    def settle(self, part: _Part) -> None:
        """The exact maximum on a part, with its tree."""
        part.tree = certify_maximum(self.net, *part.box, self.objective)
        self.offer(Fraction(part.tree["maximum"]), [Fraction(v) for v in part.tree["point"]])

    def bisect(self, parts: Sequence[_Part]) -> None:
        """Halve every part on the axis whose children have the lowest bounds.

        Every axis is tried, which costs little with few inputs. An axis already cut much finer
        than the widest one is not a candidate: near the end all children have almost the same
        bound, and the choice would otherwise fall on one useless axis for ever.
        """
        n = len(self.sides)
        lower = np.array([[float(v) for v in p.box[0]] for p in parts])
        upper = np.array([[float(v) for v in p.box[1]] for p in parts])
        middle = (lower + upper) / 2
        index = np.arange(n)
        lows = np.repeat(lower[:, None, :], 2 * n, axis=1)
        highs = np.repeat(upper[:, None, :], 2 * n, axis=1)
        lows[:, 2 * index + 1, index] = middle
        highs[:, 2 * index, index] = middle
        flat_lows, flat_highs = lows.reshape(-1, n), highs.reshape(-1, n)
        bounds, undecided = self.guide.bound(flat_lows, flat_highs)
        bounds, undecided = bounds.reshape(-1, n, 2), undecided.reshape(-1, n, 2)
        width = (upper - lower) / self.sides
        cost = np.maximum(bounds, float(self.level)).sum(axis=2)
        cost[width < width.max(axis=1, keepdims=True) * NARROWEST] = np.inf
        for i, part in enumerate(parts):
            # Once every child is below the level the costs tie; undecided neurons break it.
            axis = int(np.lexsort((undecided[i].sum(axis=1), cost[i]))[0])
            lo, hi = part.box
            at = (lo[axis] + hi[axis]) / 2
            boxes = (
                (lo, (*hi[:axis], at, *hi[axis + 1 :])),
                ((*lo[:axis], at, *lo[axis + 1 :]), hi),
            )
            left, right = (
                _Part(box, float(bounds[i, axis, side]), int(undecided[i, axis, side]))
                for side, box in enumerate(boxes)
            )
            part.cut = (axis, at, left, right)
            self.push(left)
            self.push(right)

    def climb(self) -> None:
        """Raise the best value before any cut: random points, then random steps that shrink.

        The higher the best value, the larger the parts a bound can dismiss. The climb runs in
        floating point from a fixed seed, and only its exactly evaluated end points count.
        """
        rng = np.random.default_rng(0)
        n = len(self.sides)
        low, high = (np.array([float(v) for v in side]) for side in self.box)
        points = low + (high - low) * rng.random((4096, n))
        points = points[np.argsort(-self.guide.value(points), kind="stable")[:CLIMBERS]]
        values = self.guide.value(points)
        step = 0.25
        while step > 2.0**-30:
            moves = rng.standard_normal((CLIMBERS, 32, n)) * step * (high - low)
            moves *= rng.integers(0, 2, (CLIMBERS, 32, n))  # also along faces and edges
            tried = np.clip(points[:, None, :] + moves, low, high)
            found = self.guide.value(tried.reshape(-1, n)).reshape(CLIMBERS, 32)
            j = found.argmax(axis=1)
            row = np.arange(CLIMBERS)
            better = found[row, j] > values
            points[better] = tried[row, j][better]
            values[better] = found[row, j][better]
            if not better.any():
                step /= 2
        for i in np.argsort(-values, kind="stable")[:4]:
            exact = [
                min(max(Fraction(float(v)), lo), hi)
                for v, lo, hi in zip(points[i], *self.box, strict=True)
            ]
            self.offer(self.value(exact), exact)

    def look_at_centres(self, parts: Sequence[_Part]) -> None:
        """Raise the best value with the parts' centres, evaluated exactly if they look better."""
        centres = np.array(
            [[float(lo + hi) / 2 for lo, hi in zip(*p.box, strict=True)] for p in parts]
        )
        values = self.guide.value(centres)
        i = int(values.argmax())
        if values[i] > float(self.best):
            point = [(lo + hi) / 2 for lo, hi in zip(*parts[i].box, strict=True)]
            self.offer(self.value(point), point)


def search_maximum(
    net: ExactMLP,
    lower: Sequence[Fraction],
    upper: Sequence[Fraction],
    objective: Objective | None = None,
    *,
    time_limit: float | None = None,
) -> dict[str, Any]:
    """A JSON-ready certificate that ``max_x min_j h_j(f(x)) = M`` on ``∏ [lower_k, upper_k]``.

    The meaning of ``objective`` and the value ``M`` are those of
    :func:`~mangrove.certificate.certify_maximum`; only the proof differs. Raises
    :class:`~mangrove.regions.TractabilityLimit` after ``time_limit`` seconds.
    """
    search = _start(net, lower, upper, objective, time_limit)
    parts = _run(search)
    return {
        "format": "mangrove.maximum-search-certificate",
        **_claim(search),
        "maximum": _q(search.best),
        "point": [_q(v) for v in search.point],
        "parts": parts,
    }


def prove_at_most(  # noqa: PLR0913 (the box, the question, its bound and the limit)
    net: ExactMLP,
    lower: Sequence[Fraction],
    upper: Sequence[Fraction],
    at_most: Fraction,
    *,
    objective: Objective | None = None,
    time_limit: float | None = None,
) -> dict[str, Any]:
    """A JSON-ready certificate that ``min_j h_j(f(x)) ≤ at_most`` everywhere on the box.

    This is a verifier's question, and usually far cheaper than the maximum, because most parts
    are well below the bound. Raises :class:`ExceededError`, with the point, if some point of
    the box is above it. An unsafe set ``h_j(y) ≥ 0`` for all ``j`` is avoided if the bound
    is proved for any negative ``at_most``.
    """
    search = _start(net, lower, upper, objective, time_limit, at_most)
    parts = _run(search)
    return {
        "format": "mangrove.bound-certificate",
        **_claim(search),
        "at_most": _q(at_most),
        "parts": parts,
    }


def _claim(search: _Search) -> dict[str, Any]:
    return {
        "version": 1,
        "bits": BITS,
        "lower": [_q(v) for v in search.box[0]],
        "upper": [_q(v) for v in search.box[1]],
        "objective": [[*(_q(v) for v in c), _q(d)] for c, d in search.objective],
    }


def _start(  # noqa: PLR0913, PLR0917 (shared by the two public functions)
    net: ExactMLP,
    lower: Sequence[Fraction],
    upper: Sequence[Fraction],
    objective: Objective | None,
    time_limit: float | None,
    at_most: Fraction | None = None,
) -> _Search:
    objective = _default(net) if objective is None else objective
    if not objective or any(len(c) != net.output_dim for c, _ in objective):
        raise ValueError("each objective row needs one coefficient per output")
    if not len(lower) == len(upper) == net.input_dim:
        raise ValueError("the box needs one lower and one upper bound per input")
    if any(lo >= hi for lo, hi in zip(lower, upper, strict=True)):
        raise ValueError("every side of the box needs positive length")
    if len(net.layers) == 1:
        raise ValueError("a network without hidden layers has no regions to search")
    centre = tuple((lo + hi) / 2 for lo, hi in zip(lower, upper, strict=True))
    stages = _stages(net, objective)
    search = _Search(
        net=net,
        objective=objective,
        stages=stages,
        fixed=[_IntStage.of(*stage) for stage in stages],
        guide=_Guide.of(stages),
        box=(tuple(lower), tuple(upper)),
        sides=np.array([float(hi - lo) for lo, hi in zip(lower, upper, strict=True)]),
        deadline=None if time_limit is None else time.monotonic() + time_limit,
        at_most=at_most,
        best=Fraction(0),
        point=centre,
    )
    search.best = search.value(centre)
    search.offer(search.best, centre)
    return search


def _run(search: _Search) -> list[Any]:
    """Settle every part of the box; the bisection tree in preorder."""
    search.climb()
    bounds, undecided = search.guide.bound(
        *(np.array([[float(v) for v in side]]) for side in search.box)
    )
    root = _Part(search.box, float(bounds[0]), int(undecided[0]))
    search.push(root)
    while search.queue:
        search.check_time()
        batch: list[_Part] = []
        while search.queue and len(batch) < BATCH:
            _, _, part = heapq.heappop(search.queue)
            # The float bound says a part can go; the integers decide. The level only rises, so a
            # part dismissed against today's level stays dismissed against the final one.
            if part.bound <= search.level and search.dismissed(part):
                continue
            if part.undecided <= EXACT_BELOW:
                search.settle(part)
                break  # the best value may have risen; look at the queue again
            batch.append(part)
        if batch:
            search.look_at_centres(batch)
            search.bisect(batch)

    nodes: list[Any] = []
    stack = [root]
    while stack:
        part = stack.pop()
        if part.cut is not None:
            axis, at, left, right = part.cut
            nodes.append(["cut", axis, _q(at)])
            stack += [right, left]
        elif part.tree is not None:
            nodes.append(["tree", part.tree["nodes"]])
        else:
            nodes.append(["bound"])
    return nodes
