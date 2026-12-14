"""Exact enumeration of activation regions and region counts under each definition.

Enumeration splits layer by layer. On a region where the activation pattern of layers ``1..l-1``
is fixed, the layer-``l`` input is an affine function ``M x + m`` of the network input, so each
layer-``l`` pre-activation ``g_j(x) = ⟨(W_l M)_j, x⟩ + (W_l m + b_l)_j`` is affine there too.
Splitting the region by ``g_j > 0`` (active) and ``g_j ≤ 0`` (inactive), one neuron at a time, and
keeping the non-empty pieces yields exactly the activation regions of Stargalla et al.'s
Definition 1. Inactive neurons output 0 and active ones pass ``g_j`` through, so the next layer's
input on each piece is ``D (W_l M) x + D (W_l m + b_l)``, with ``D`` the 0/1 diagonal of the
pattern.

Exactness comes from ``mangrove.polyhedra``: every emptiness and dimension question is an LP solved
over the rationals, so degenerate configurations need no special handling.
"""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import combinations

from mangrove.exact import QMatrix
from mangrove.network import ExactMLP, Layer
from mangrove.polyhedra import (
    Constraint,
    LPCounter,
    affine_dimension,
    closure,
    is_nonempty,
    margin,
    rank,
    vertices,
)

__all__ = [
    "Domain",
    "Enumeration",
    "Piece",
    "Pieces",
    "Region",
    "RegionCounts",
    "TractabilityLimit",
    "Vertex",
    "complex_vertices",
    "count_regions",
    "enumerate_regions",
    "function_pieces",
    "realise_sign_sequence",
    "zero_set_condition",
    "zero_set_rank",
]

_ZERO = Fraction(0)
_ONE = Fraction(1)

type Pattern = tuple[tuple[bool, ...], ...]
type AffineMap = tuple[tuple[tuple[Fraction, ...], ...], tuple[Fraction, ...]]


class TractabilityLimit(RuntimeError):  # noqa: N818 (a limit reached, not a programming error)
    """Enumeration stopped because a region or time limit was reached."""


@dataclass(frozen=True, slots=True)
class Domain:
    """A polyhedral input domain, possibly described with auxiliary (lifted) variables.

    ``constraints`` are over ``dim + extra`` variables. The first ``dim`` are the network input; the
    ``extra`` ones exist only to describe the domain compactly (the ℓ1 ball). Regions are subsets of
    the projection onto the first ``dim`` variables.
    """

    name: str
    dim: int
    extra: int
    constraints: tuple[Constraint, ...]
    # a ↦ max ⟨a, x⟩ over the domain, where it has a closed form; None when it does not.
    support: Callable[[Sequence[Fraction]], Fraction] | None = field(
        default=None, compare=False, repr=False
    )

    @property
    def n_vars(self) -> int:
        return self.dim + self.extra

    def constant_side(self, a: Sequence[Fraction], c: Fraction) -> bool | None:
        """Whether ``g(x) = ⟨a, x⟩ + c`` is positive everywhere on the domain (True), non-positive
        everywhere (False), or neither, as far as can be told without an LP (None).

        With ``h`` the support function, ``g`` ranges over ``[c - h(-a), c + h(a)]``. This settles
        most neurons of a small neighbourhood with no LP. The two sides are the two branches of
        ReLU, so a ``g ≥ 0`` that touches zero is left undecided: its inactive part is non-empty.
        """
        if not any(a):
            return c > 0
        if self.support is None:
            return None
        if c + self.support(a) <= 0:
            return False
        if c - self.support([-v for v in a]) > 0:
            return True
        return None

    @classmethod
    def whole_space(cls, n: int) -> Domain:
        return cls(f"R^{n}", n, 0, ())

    @classmethod
    def box(cls, n: int, lo: Fraction = -_ONE, hi: Fraction = _ONE) -> Domain:
        """``[lo, hi]^n``."""
        if not lo < hi:
            raise ValueError("need lo < hi")
        cons = []
        for i in range(n):
            e = tuple(_ONE if k == i else _ZERO for k in range(n))
            cons.append(Constraint(e, -lo, strict=False))  # x_i - lo ≥ 0
            cons.append(Constraint(tuple(-v for v in e), hi, strict=False))  # hi - x_i ≥ 0

        def support(a: Sequence[Fraction]) -> Fraction:
            return sum((v * (hi if v > 0 else lo) for v in a), _ZERO)

        return cls(f"[{lo},{hi}]^{n}", n, 0, tuple(cons), support)

    @classmethod
    def l1_ball(cls, p: int, radius: Fraction) -> Domain:
        """``{t ∈ R^p : Σ|t_i| ≤ radius}``, the cross-polytope of the local regime.

        Written with auxiliary ``u`` as ``u_i ≥ t_i``, ``u_i ≥ -t_i``, ``Σ u_i ≤ radius``: 2p + 1
        inequalities instead of the 2^p facets of the ball itself. Its projection onto ``t`` is the
        ball, and strict feasibility projects too, so emptiness and full-dimensionality answers are
        unchanged.
        """
        if radius <= 0:
            raise ValueError("radius must be positive")
        nv = 2 * p
        cons = []
        for i in range(p):
            t = [_ZERO] * nv
            u = [_ZERO] * nv
            t[i], u[p + i] = -_ONE, _ONE
            cons.append(
                Constraint(tuple(a + b for a, b in zip(t, u, strict=True)), _ZERO, strict=False)
            )
            t[i] = _ONE
            cons.append(
                Constraint(tuple(a + b for a, b in zip(t, u, strict=True)), _ZERO, strict=False)
            )
        cons.append(
            Constraint(tuple(_ZERO if k < p else -_ONE for k in range(nv)), radius, strict=False)
        )

        def support(a: Sequence[Fraction]) -> Fraction:  # the ℓ1 and ℓ∞ norms are dual
            return radius * max(abs(v) for v in a)

        return cls(f"l1({p},{radius})", p, p, tuple(cons), support)


@dataclass(frozen=True, slots=True)
class Region:
    """One non-empty activation region.

    ``constraints`` are the network's inequalities only, over the domain's variables, without those
    the domain already implies; intersect with ``domain.constraints`` for the full description.
    ``affine_map`` is the network's exact output map ``x ↦ A x + c`` on the region, and
    ``witness`` a point in it (interior if full-dimensional).
    """

    pattern: Pattern
    constraints: tuple[Constraint, ...]
    full_dimensional: bool
    witness: tuple[Fraction, ...]
    affine_map: AffineMap


@dataclass(frozen=True, slots=True)
class Enumeration:
    domain: Domain
    regions: tuple[Region, ...]
    lp_count: int
    seconds: float

    @property
    def full_dimensional(self) -> tuple[Region, ...]:
        return tuple(r for r in self.regions if r.full_dimensional)

    @property
    def cutting_neurons(self) -> frozenset[tuple[int, int]]:
        """``(layer, neuron)`` pairs whose zero set passes through the domain's interior: both
        states occur on full-dimensional regions.

        Read off the patterns, not recorded while splitting: a hyperplane that coincides with an
        earlier one splits no cell, yet its neuron does change state.
        """
        full = self.full_dimensional
        return frozenset(
            (k, j)
            for k, first in enumerate(full[0].pattern if full else ())
            for j, bit in enumerate(first)
            if any(r.pattern[k][j] != bit for r in full)
        )


@dataclass(slots=True)
class _Part:
    bits: tuple[bool, ...]
    constraints: tuple[Constraint, ...]
    witness: tuple[Fraction, ...]
    full: bool


@dataclass(slots=True)
class _Cell:
    pattern: Pattern
    constraints: tuple[Constraint, ...]
    witness: tuple[Fraction, ...]
    full: bool
    m_lin: QMatrix  # (width, dim): layer input = m_lin x + m_off
    m_off: QMatrix  # (width, 1)


@dataclass(slots=True)
class _Budget:
    max_regions: int | None
    deadline: float | None
    counter: LPCounter = field(default_factory=LPCounter)

    def check(self, n_cells: int) -> None:
        if self.max_regions is not None and n_cells > self.max_regions:
            raise TractabilityLimit(f"more than {self.max_regions} regions")
        if self.deadline is not None and time.monotonic() > self.deadline:
            raise TractabilityLimit("time limit reached")


def _pad(a: Sequence[Fraction], n_vars: int) -> tuple[Fraction, ...]:
    return (*a, *([_ZERO] * (n_vars - len(a))))


@dataclass(frozen=True, slots=True)
class _Context:
    domain: Domain
    keep_lower_dimensional: bool
    budget: _Budget


def _split(part: _Part, a: tuple[Fraction, ...], c: Fraction, ctx: _Context) -> list[_Part]:
    """Split one piece by ``g = ⟨a, x⟩ + c``; return the non-empty children."""
    domain, budget = ctx.domain, ctx.budget
    pos = Constraint(a, c, strict=True)
    neg = Constraint(tuple(-v for v in a), -c, strict=False)
    v = pos.value(part.witness)
    children: list[_Part] = []
    for bit, con in ((True, pos), (False, neg)):
        cons = (*part.constraints, con)
        on_this_side = v > 0 if bit else v <= 0
        if on_this_side and (not part.full or v != 0):
            # The witness lies on this side; if it was interior and v ≠ 0 it stays interior.
            children.append(_Part((*part.bits, bit), cons, part.witness, part.full))
            continue
        all_cons = (*domain.constraints, *cons)
        if part.full:
            res = margin(all_cons, domain.n_vars, all_strict=True, counter=budget.counter)
            if res.margin is not None and res.margin > 0 and res.witness is not None:
                children.append(_Part((*part.bits, bit), cons, res.witness, True))
                continue
        if part.full and not ctx.keep_lower_dimensional:
            continue
        if on_this_side:
            children.append(_Part((*part.bits, bit), cons, part.witness, False))
            continue
        ok, w = is_nonempty(all_cons, domain.n_vars, counter=budget.counter)
        if ok and w is not None:
            children.append(_Part((*part.bits, bit), cons, w, False))
    return children


def enumerate_regions(
    net: ExactMLP,
    domain: Domain,
    *,
    lower_dimensional: bool = True,
    max_regions: int | None = None,
    time_limit: float | None = None,
) -> Enumeration:
    """All non-empty activation regions of ``net`` on ``domain``.

    With ``lower_dimensional=False`` only full-dimensional regions are kept (Definition 2), which
    is cheaper. Raises :class:`TractabilityLimit` when ``max_regions`` or ``time_limit`` (seconds)
    is exceeded.
    """
    if net.input_dim != domain.dim:
        raise ValueError(
            f"network input dimension {net.input_dim} != domain dimension {domain.dim}"
        )
    start = time.monotonic()
    budget = _Budget(max_regions, None if time_limit is None else start + time_limit)
    nv = domain.n_vars

    res = margin(domain.constraints, nv, all_strict=True, counter=budget.counter)
    if res.margin is None or res.margin <= 0 or res.witness is None:
        raise ValueError(f"domain {domain.name} is empty or not full-dimensional")
    identity = QMatrix(
        [[_ONE if i == j else _ZERO for j in range(net.input_dim)] for i in range(net.input_dim)]
    )
    cells = [_Cell((), (), res.witness, True, identity, QMatrix.zeros(net.input_dim, 1))]
    ctx = _Context(domain, lower_dimensional, budget)

    for layer in net.layers[:-1]:
        new_cells: list[_Cell] = []
        for cell in cells:
            z_lin = layer.weight @ cell.m_lin
            z_off = layer.weight @ cell.m_off + layer.bias
            z_rows = z_lin.rows()
            z_c = z_off.column_values()
            parts = [_Part((), cell.constraints, cell.witness, cell.full)]
            for j in range(layer.out_dim):
                side = domain.constant_side(z_rows[j], z_c[j])
                if side is not None:
                    for part in parts:
                        part.bits = (*part.bits, side)
                    continue
                a = _pad(z_rows[j], nv)
                next_parts: list[_Part] = []
                for part in parts:
                    next_parts.extend(_split(part, a, z_c[j], ctx))
                parts = next_parts
                budget.check(len(new_cells) + len(parts))
            for part in parts:
                new_cells.append(
                    _Cell(
                        (*cell.pattern, part.bits),
                        part.constraints,
                        part.witness,
                        part.full,
                        z_lin.keep_rows(part.bits),
                        z_off.keep_rows(part.bits),
                    )
                )
        cells = new_cells

    last = net.layers[-1]
    regions = []
    for cell in cells:
        out_lin = last.weight @ cell.m_lin
        out_off = last.weight @ cell.m_off + last.bias
        regions.append(
            Region(
                pattern=cell.pattern,
                constraints=cell.constraints,
                full_dimensional=cell.full,
                witness=cell.witness,
                affine_map=(out_lin.rows(), out_off.column_values()),
            )
        )
    return Enumeration(
        domain=domain,
        regions=tuple(regions),
        lp_count=budget.counter.count,
        seconds=time.monotonic() - start,
    )


@dataclass(frozen=True, slots=True)
class RegionCounts:
    """Counts under Stargalla, Hertrich and Reichman's definitions.

    ``r3_bounds`` is the interval known to contain R3 (convex regions), ``(r4, r2)``. ``r1`` is
    ``None`` when lower-dimensional regions were not enumerated.
    """

    r1: int | None
    r2: int
    r4: int
    r5: int
    r6: int
    r3_bounds: tuple[int, int]
    lp_count: int
    seconds: float


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, i: int, j: int) -> None:
        self.parent[self.find(i)] = self.find(j)

    def groups(self) -> list[tuple[int, ...]]:
        out: dict[int, list[int]] = defaultdict(list)
        for i in range(len(self.parent)):
            out[self.find(i)].append(i)
        return [tuple(g) for g in out.values()]


@dataclass(frozen=True, slots=True)
class Piece:
    """A maximal connected set on which the network is one affine map.

    ``regions`` index into :attr:`Enumeration.full_dimensional`; the piece is the union of those
    regions' closures, intersected with the domain.
    """

    affine_map: AffineMap
    regions: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class Pieces:
    """Pieces under Definition 4 (open connected) and Definition 5 (closed connected)."""

    open_connected: tuple[Piece, ...]
    closed_connected: tuple[Piece, ...]
    lp_count: int


def function_pieces(enum: Enumeration, *, deadline: float | None = None) -> Pieces:
    """Group full-dimensional regions with equal affine maps into connected pieces.

    Two such regions belong to one open connected piece (Definition 4) when their closures meet
    in dimension n - 1, since the union of two open regions with the same map that share a facet
    is connected through the relative interior of that facet. For closed connected pieces
    (Definition 5), touching anywhere is enough. Both relations are closed under transitivity by
    union-find. Dimensions are exact (``affine_dimension``).

    Raises :class:`TractabilityLimit` once ``time.monotonic()`` passes ``deadline``: the number of
    pairs is quadratic when many regions share a map, as on a network that is constant there.
    """
    domain = enum.domain
    full = enum.full_dimensional
    counter = LPCounter()
    by_map: dict[AffineMap, list[int]] = defaultdict(list)
    for i, r in enumerate(full):
        by_map[r.affine_map].append(i)
    uf4 = _UnionFind(len(full))
    uf5 = _UnionFind(len(full))
    for members in by_map.values():
        for i, j in combinations(members, 2):
            # Joined in the finer relation means joined in both, so the pair has nothing to add.
            if uf4.find(i) == uf4.find(j):
                continue
            if deadline is not None and time.monotonic() > deadline:
                raise TractabilityLimit("time limit reached")
            meet = (
                *domain.constraints,
                *closure(full[i].constraints),
                *closure(full[j].constraints),
            )
            dim = affine_dimension(meet, domain.n_vars, keep=domain.dim, counter=counter)
            if dim >= 0:
                uf5.union(i, j)
            if dim == domain.dim - 1:
                uf4.union(i, j)

    def pieces(uf: _UnionFind) -> tuple[Piece, ...]:
        return tuple(Piece(full[g[0]].affine_map, g) for g in uf.groups())

    return Pieces(pieces(uf4), pieces(uf5), counter.count)


def count_regions(
    net: ExactMLP,
    domain: Domain,
    *,
    lower_dimensional: bool = True,
    max_regions: int | None = None,
    time_limit: float | None = None,
) -> RegionCounts:
    """Region counts of ``net`` on ``domain`` under Definitions 1, 2, 4, 5, 6 and bounds for 3.

    ``time_limit`` (seconds) covers the whole count: finding the regions and joining them.
    """
    deadline = None if time_limit is None else time.monotonic() + time_limit
    enum = enumerate_regions(
        net,
        domain,
        lower_dimensional=lower_dimensional,
        max_regions=max_regions,
        time_limit=time_limit,
    )
    pieces = function_pieces(enum, deadline=deadline)
    r4, r5 = len(pieces.open_connected), len(pieces.closed_connected)
    r6 = len({p.affine_map for p in pieces.open_connected})
    full = enum.full_dimensional

    r2 = len(full)
    return RegionCounts(
        r1=len(enum.regions) if lower_dimensional else None,
        r2=r2,
        r4=r4,
        r5=r5,
        r6=r6,
        r3_bounds=(r4, r2),
        lp_count=enum.lp_count + pieces.lp_count,
        seconds=enum.seconds,
    )


@dataclass(frozen=True, slots=True)
class Vertex:
    """A vertex of the canonical polyhedral complex, with the sign (+1, 0, -1) of every neuron's
    pre-activation there, hidden layers first and the output neurons last."""

    point: tuple[Fraction, ...]
    signs: tuple[int, ...]


def _sign(v: Fraction) -> int:
    return (v > 0) - (v < 0)


def complex_vertices(net: ExactMLP, *, time_limit: float | None = None) -> tuple[Vertex, ...]:
    """Vertices of the canonical polyhedral complex of ``net`` on ``R^n``, exactly.

    The complex is cut by every hidden neuron's bent hyperplane and by the zero set of every
    output (the decision boundary), as in Grigsby and Lindsey (arXiv 2008.09052) and Masden
    (arXiv 2207.07696). Appending an identity layer turns the outputs into hidden neurons, so
    the ordinary enumeration splits by their signs too. The 0-cells of a polyhedral complex are
    the vertices of its maximal cells, so the union of the region closures' vertices is the
    vertex set.
    """
    k = net.output_dim
    identity = QMatrix([[_ONE if i == j else _ZERO for j in range(k)] for i in range(k)])
    extended = ExactMLP((*net.layers, Layer(identity, QMatrix.zeros(k, 1))))
    n = net.input_dim
    enum = enumerate_regions(
        extended, Domain.whole_space(n), lower_dimensional=False, time_limit=time_limit
    )
    points: set[tuple[Fraction, ...]] = set()
    for region in enum.full_dimensional:
        points.update(vertices(region.constraints, n))
    result = []
    for p in sorted(points):
        hidden = [_sign(v) for layer in net.preactivations(p) for v in layer]
        output = [_sign(v) for v in net(p)]
        result.append(Vertex(p, (*hidden, *output)))
    return tuple(result)


def _signed_preactivations(
    net: ExactMLP, signs: Sequence[int]
) -> list[tuple[tuple[Fraction, ...], Fraction]]:
    """Every neuron's pre-activation ``a·x + c`` on the closure of the sign region of ``signs``.

    Fixing the signs fixes the activation pattern (positive means active). A neuron with sign 0
    outputs 0 on its own hyperplane from either side, so the maps are well defined there too.
    """
    n = net.input_dim
    widths = [*net.hidden_widths, net.output_dim]
    if len(signs) != sum(widths):
        raise ValueError(f"expected {sum(widths)} signs, got {len(signs)}")
    maps: list[tuple[tuple[Fraction, ...], Fraction]] = []
    lin = QMatrix([[_ONE if i == j else _ZERO for j in range(n)] for i in range(n)])
    off = QMatrix.zeros(n, 1)
    k = 0
    for layer in net.layers:
        z_lin = layer.weight @ lin
        z_off = layer.weight @ off + layer.bias
        layer_signs = signs[k : k + layer.out_dim]
        k += layer.out_dim
        maps += zip(z_lin.rows(), z_off.column_values(), strict=True)
        keep = [_ONE if s > 0 else _ZERO for s in layer_signs]
        mask = QMatrix(
            [[keep[i] if i == j else _ZERO for j in range(len(keep))] for i in range(len(keep))]
        )
        lin, off = mask @ z_lin, mask @ z_off
    return maps


def realise_sign_sequence(net: ExactMLP, signs: Sequence[int]) -> tuple[Fraction, ...] | None:
    """A point where every neuron's pre-activation has the given sign, or ``None`` if none exists.

    ``signs`` lists +1, 0 or -1 for every hidden neuron, layer by layer, then for every output, as
    in :class:`Vertex`. On the sign region each pre-activation is affine, so the sequence is a
    system of strict inequalities (±1) and equations (0), decided by one exact LP. ``None`` is a
    certificate that no point of ``R^n`` carries the sequence.
    """
    cons: list[Constraint] = []
    for (a, c), s in zip(_signed_preactivations(net, signs), signs, strict=True):
        minus = tuple(-v for v in a)
        if s > 0:
            cons.append(Constraint(a, c, strict=True))
        elif s < 0:
            cons.append(Constraint(minus, -c, strict=True))
        else:  # z = 0 as z ≥ 0 and -z ≥ 0
            cons += [Constraint(a, c, strict=False), Constraint(minus, -c, strict=False)]
    ok, witness = is_nonempty(cons, net.input_dim)
    return witness if ok else None


def zero_set_rank(net: ExactMLP, signs: Sequence[int]) -> int:
    """Rank of the equations ``z_i = 0`` for the neurons with sign 0, on their sign region.

    A vertex of the canonical complex solves n of these equations, so it needs rank n. Fewer
    means the system is singular: the zero sets are parallel there (or coincide), and a solver
    that does not test the rank returns a point that is not a vertex at all.
    """
    maps = _signed_preactivations(net, signs)
    return rank([maps[i][0] for i, s in enumerate(signs) if s == 0], net.input_dim)


def zero_set_condition(net: ExactMLP, signs: Sequence[int]) -> Fraction | None:
    """Condition number ``‖A‖∞ ‖A⁻¹‖∞`` of the equations that determine a vertex, exactly.

    Its inverse is the relative size of the smallest change of ``A`` that makes the system singular,
    that is, makes the zero sets parallel. ``None`` if ``A`` is singular already or not square.
    """
    maps = _signed_preactivations(net, signs)
    rows = [maps[i][0] for i, s in enumerate(signs) if s == 0]
    n = net.input_dim
    if len(rows) != n or rank(rows, n) < n:
        return None
    norms = (
        max(sum((abs(v) for v in row), _ZERO) for row in m)
        for m in (rows, QMatrix(rows).inverse().rows())
    )
    return next(norms) * next(norms)
