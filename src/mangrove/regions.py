"""Exact enumeration of activation regions and region counts under each definition (decision 005).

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
from collections.abc import Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import combinations

from mangrove.exact import QMatrix
from mangrove.network import ExactMLP
from mangrove.polyhedra import (
    Constraint,
    LPCounter,
    affine_dimension,
    closure,
    is_nonempty,
    margin,
)

__all__ = [
    "Domain",
    "Enumeration",
    "Region",
    "RegionCounts",
    "TractabilityLimit",
    "count_regions",
    "enumerate_regions",
]

_ZERO = Fraction(0)
_ONE = Fraction(1)
_BOTH_SIDES = 2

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

    @property
    def n_vars(self) -> int:
        return self.dim + self.extra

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
        return cls(f"[{lo},{hi}]^{n}", n, 0, tuple(cons))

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
        return cls(f"l1({p},{radius})", p, p, tuple(cons))


@dataclass(frozen=True, slots=True)
class Region:
    """One non-empty activation region.

    ``constraints`` are the network's inequalities only, over the domain's variables; intersect
    with ``domain.constraints`` for the full description. ``affine_map`` is the network's exact
    output map ``x ↦ A x + c`` on the region, and ``witness`` a point in it (interior if
    full-dimensional).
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
    cutting_neurons: frozenset[tuple[int, int]]
    lp_count: int
    seconds: float

    @property
    def full_dimensional(self) -> tuple[Region, ...]:
        return tuple(r for r in self.regions if r.full_dimensional)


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


def _split(
    part: _Part, a: tuple[Fraction, ...], c: Fraction, ctx: _Context
) -> tuple[list[_Part], bool]:
    """Split one piece by ``g = ⟨a, x⟩ + c``; return the non-empty children and whether g cuts it.

    "Cuts" means both children are full-dimensional: the hyperplane passes through the interior.
    """
    domain, budget = ctx.domain, ctx.budget
    pos = Constraint(a, c, strict=True)
    neg = Constraint(tuple(-v for v in a), -c, strict=False)
    v = pos.value(part.witness)
    children: list[_Part] = []
    full_flags: list[bool] = []
    for bit, con in ((True, pos), (False, neg)):
        cons = (*part.constraints, con)
        on_this_side = v > 0 if bit else v <= 0
        if on_this_side and (not part.full or v != 0):
            # The witness lies on this side; if it was interior and v ≠ 0 it stays interior.
            children.append(_Part((*part.bits, bit), cons, part.witness, part.full))
            full_flags.append(part.full)
            continue
        all_cons = (*domain.constraints, *cons)
        if part.full:
            res = margin(all_cons, domain.n_vars, all_strict=True, counter=budget.counter)
            if res.margin is not None and res.margin > 0 and res.witness is not None:
                children.append(_Part((*part.bits, bit), cons, res.witness, True))
                full_flags.append(True)
                continue
        if part.full and not ctx.keep_lower_dimensional:
            continue
        if on_this_side:
            children.append(_Part((*part.bits, bit), cons, part.witness, False))
            full_flags.append(False)
            continue
        ok, w = is_nonempty(all_cons, domain.n_vars, counter=budget.counter)
        if ok and w is not None:
            children.append(_Part((*part.bits, bit), cons, w, False))
            full_flags.append(False)
    cuts = len(full_flags) == _BOTH_SIDES and all(full_flags)
    return children, cuts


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
    cutting: set[tuple[int, int]] = set()
    ctx = _Context(domain, lower_dimensional, budget)

    for depth, layer in enumerate(net.layers[:-1]):
        new_cells: list[_Cell] = []
        for cell in cells:
            z_lin = layer.weight @ cell.m_lin
            z_off = layer.weight @ cell.m_off + layer.bias
            z_rows = z_lin.rows()
            z_c = z_off.column_values()
            parts = [_Part((), cell.constraints, cell.witness, cell.full)]
            for j in range(layer.out_dim):
                a = _pad(z_rows[j], nv)
                next_parts: list[_Part] = []
                for part in parts:
                    children, cuts = _split(part, a, z_c[j], ctx)
                    next_parts.extend(children)
                    if cuts:
                        cutting.add((depth, j))
                parts = next_parts
                budget.check(len(new_cells) + len(parts))
            for part in parts:
                mask = QMatrix(
                    [
                        [_ONE if (i == k and part.bits[i]) else _ZERO for k in range(layer.out_dim)]
                        for i in range(layer.out_dim)
                    ]
                )
                new_cells.append(
                    _Cell(
                        (*cell.pattern, part.bits),
                        part.constraints,
                        part.witness,
                        part.full,
                        mask @ z_lin,
                        mask @ z_off,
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
        cutting_neurons=frozenset(cutting),
        lp_count=budget.counter.count,
        seconds=time.monotonic() - start,
    )


@dataclass(frozen=True, slots=True)
class RegionCounts:
    """Counts under Stargalla, Hertrich and Reichman's definitions (decision 003, section 3.4).

    ``r3_bounds`` is the interval known to contain R3 (convex regions), ``(r4, r2)``. Fields are
    ``None`` when not computed: R1 needs lower-dimensional regions, R4 and R5 need a domain
    without auxiliary variables.
    """

    r1: int | None
    r2: int
    r4: int | None
    r5: int | None
    r6: int
    r3_bounds: tuple[int, int] | None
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

    def components(self) -> int:
        return len({self.find(i) for i in range(len(self.parent))})


def count_regions(
    net: ExactMLP,
    domain: Domain,
    *,
    lower_dimensional: bool = True,
    max_regions: int | None = None,
    time_limit: float | None = None,
) -> RegionCounts:
    """Region counts of ``net`` on ``domain`` under Definitions 1, 2, 4, 5, 6 and bounds for 3."""
    enum = enumerate_regions(
        net,
        domain,
        lower_dimensional=lower_dimensional,
        max_regions=max_regions,
        time_limit=time_limit,
    )
    full = enum.full_dimensional
    counter = LPCounter()
    by_map: dict[AffineMap, list[int]] = defaultdict(list)
    for i, r in enumerate(full):
        by_map[r.affine_map].append(i)
    r6 = len(by_map)

    r4: int | None = None
    r5: int | None = None
    if domain.extra == 0:
        uf4 = _UnionFind(len(full))
        uf5 = _UnionFind(len(full))
        n = domain.dim
        for members in by_map.values():
            for i, j in combinations(members, 2):
                meet = (
                    *domain.constraints,
                    *closure(full[i].constraints),
                    *closure(full[j].constraints),
                )
                dim = affine_dimension(meet, domain.n_vars, counter=counter)
                if dim >= 0:
                    uf5.union(i, j)
                if dim == n - 1:
                    uf4.union(i, j)
        r4, r5 = uf4.components(), uf5.components()

    r2 = len(full)
    return RegionCounts(
        r1=len(enum.regions) if lower_dimensional else None,
        r2=r2,
        r4=r4,
        r5=r5,
        r6=r6,
        r3_bounds=None if r4 is None else (r4, r2),
        lp_count=enum.lp_count + counter.count,
        seconds=enum.seconds,
    )
