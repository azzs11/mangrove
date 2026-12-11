"""Exact linear programming on polyhedra given by strict and non-strict inequalities.

A region of a ReLU network is ``{x : g_i(x) > 0 for active i, g_i(x) ≤ 0 for inactive i}``
intersected with the domain, a mix of strict and non-strict affine inequalities. Everything here
works with :class:`Constraint` lists and decides questions about them exactly with ``cdd.gmp``.

Non-emptiness with strict rows uses a margin LP:

    maximise s  subject to  g(x) ≥ s for strict rows,  g(x) ≥ 0 for non-strict rows,  s ≤ 1.

The set is non-empty if and only if the LP is feasible with optimum s > 0 (or there are no strict
rows). It is full-dimensional if and only if the same LP with *every* row strict has s > 0, because
a polyhedron has non-empty interior exactly when its inequalities with non-zero normal can all hold
strictly. Rows with zero normal are decided before the LP: they hold everywhere or nowhere, and
treating the vacuous 0 ≥ 0 (a dead neuron's inactive side) as strict would wrongly empty the set.
The cap s ≤ 1 keeps the LP bounded without changing the sign of the optimum.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

import cdd
import cdd.gmp
import flint

__all__ = [
    "Constraint",
    "LPCounter",
    "affine_dimension",
    "closure",
    "is_nonempty",
    "linf_inradius",
    "margin",
    "rank",
    "vertices",
]

_ZERO = Fraction(0)
_ONE = Fraction(1)


@dataclass(frozen=True, slots=True)
class Constraint:
    """``⟨a, x⟩ + c > 0`` if ``strict``, else ``⟨a, x⟩ + c ≥ 0``."""

    a: tuple[Fraction, ...]
    c: Fraction
    strict: bool

    def value(self, x: Sequence[Fraction]) -> Fraction:
        return sum((ai * xi for ai, xi in zip(self.a, x, strict=True)), self.c)

    def holds(self, x: Sequence[Fraction]) -> bool:
        v = self.value(x)
        return v > 0 if self.strict else v >= 0


class LPCounter:
    """Counts LP solves so runs can report their cost."""

    __slots__ = ("count",)

    def __init__(self) -> None:
        self.count = 0


@dataclass(frozen=True, slots=True)
class MarginResult:
    """Optimum of the margin LP and a point attaining it (``None`` when infeasible)."""

    margin: Fraction | None
    witness: tuple[Fraction, ...] | None


def margin(
    constraints: Sequence[Constraint],
    n_vars: int,
    *,
    all_strict: bool = False,
    counter: LPCounter | None = None,
) -> MarginResult:
    """Solve the margin LP exactly (see the module docstring)."""
    if counter is not None:
        counter.count += 1
    rows: list[list[Fraction]] = []
    for con in constraints:
        if len(con.a) != n_vars:
            raise ValueError(f"constraint has {len(con.a)} coefficients, expected {n_vars}")
        if not any(con.a):
            # A row with zero normal is true everywhere or nowhere. Decide it here: "all strict"
            # must not turn the vacuous 0 ≥ 0 (a dead neuron's inactive side) into 0 > 0.
            if con.c > 0 or (con.c == 0 and not con.strict):
                continue
            return MarginResult(None, None)
        strict = con.strict or all_strict
        # cdd rows are [b, a_1..a_n, a_s] meaning b + a·x + a_s·s ≥ 0.
        rows.append([con.c, *con.a, -_ONE if strict else _ZERO])
    rows.append([_ONE, *([_ZERO] * n_vars), -_ONE])  # s ≤ 1
    rows.append([_ZERO, *([_ZERO] * n_vars), _ONE])  # objective: maximise s
    lp = cdd.gmp.linprog_from_array(rows, obj_type=cdd.LPObjType.MAX)
    cdd.gmp.linprog_solve(lp)
    if lp.status == cdd.LPStatusType.INCONSISTENT:
        return MarginResult(None, None)
    if lp.status != cdd.LPStatusType.OPTIMAL:
        raise RuntimeError(f"unexpected LP status {lp.status!r}")
    solution = tuple(Fraction(v) for v in lp.primal_solution)
    return MarginResult(Fraction(lp.obj_value), solution[:n_vars])


def is_nonempty(
    constraints: Sequence[Constraint], n_vars: int, *, counter: LPCounter | None = None
) -> tuple[bool, tuple[Fraction, ...] | None]:
    """Whether the set is non-empty, with a point in it when it is."""
    res = margin(constraints, n_vars, counter=counter)
    if res.margin is None:
        return False, None
    has_strict = any(c.strict and any(c.a) for c in constraints)
    if has_strict and res.margin <= 0:
        return False, None
    return True, res.witness


def closure(constraints: Sequence[Constraint]) -> tuple[Constraint, ...]:
    """The same inequalities made non-strict.

    For a non-empty set this is its topological closure only when the strict system is
    full-dimensional; callers use it on full-dimensional regions.
    """
    return tuple(Constraint(c.a, c.c, strict=False) for c in constraints)


def rank(rows: Sequence[Sequence[Fraction]], n_cols: int) -> int:
    """Exact rank of a rational matrix given by rows (FLINT fraction-free elimination)."""
    if not rows or n_cols == 0:
        return 0
    flat = [flint.fmpq(Fraction(v).numerator, Fraction(v).denominator) for r in rows for v in r]
    return int(flint.fmpq_mat(len(rows), n_cols, flat).rank())


def affine_dimension(
    constraints: Sequence[Constraint],
    n_vars: int,
    *,
    keep: int | None = None,
    counter: LPCounter | None = None,
) -> int:
    """Dimension of the closed polyhedron ``{z : ⟨a, z⟩ + c ≥ 0}``, or of its projection onto the
    first ``keep`` coordinates; -1 if it is empty.

    Strictness is ignored. ``cdd.gmp`` finds the implicit equalities ``E z = e``, the rows that hold
    with equality on the whole set, so its affine hull is ``{z : E z = e}`` and its dimension is
    ``n_vars - rank E``. Projection commutes with taking affine hulls, so the projection onto
    ``x = z[:keep]`` has dimension ``dim ker E - dim (ker E ∩ {x = 0})``, that is
    ``keep - rank E + rank E_u``, with ``E_u`` the columns of ``E`` for the dropped coordinates.
    This lets lifted domains (the ℓ1 ball) be used without listing their facets.
    """
    keep = n_vars if keep is None else keep
    if not 0 <= keep <= n_vars:
        raise ValueError(f"keep must lie in [0, {n_vars}]")
    closed = closure(constraints)
    nonempty, _ = is_nonempty(closed, n_vars, counter=counter)
    if not nonempty:
        return -1
    if not closed:
        return keep
    mat = cdd.gmp.matrix_from_array([[c.c, *c.a] for c in closed], rep_type=cdd.RepType.INEQUALITY)
    cdd.gmp.matrix_canonicalize(mat)
    rows = mat.array
    equalities = [rows[i][1:] for i in sorted(mat.lin_set)]
    dropped = [r[keep:] for r in equalities]
    return keep - rank(equalities, n_vars) + rank(dropped, n_vars - keep)


def linf_inradius(
    constraints: Sequence[Constraint],
    n_vars: int,
    *,
    counter: LPCounter | None = None,
) -> Fraction | None:
    """Radius of the largest ℓ∞ ball inside the closed polyhedron, capped at 1.

    The cube ``x + [-ρ, ρ]^n`` satisfies ``⟨a, ·⟩ + c ≥ 0`` exactly when ``⟨a, x⟩ + c ≥ ρ ‖a‖₁``
    (the minimum of ``⟨a, ·⟩`` over the cube is attained at a vertex). So dividing each row by
    ``‖a‖₁`` turns the margin LP into the inradius LP, and the answer stays rational. The Euclidean
    inradius ``r`` used by floating-point tools then satisfies ``ρ ≤ r ≤ √n ρ``, since the cube
    of half-width ρ contains the ball of radius ρ and the ball of radius r contains the cube of
    half-width ``r / √n``. Returns ``None`` if the polyhedron is empty.
    """
    scaled = []
    for con in constraints:
        norm = sum(abs(v) for v in con.a)
        if norm == 0:
            if con.c < 0:
                return None
            continue
        scaled.append(Constraint(tuple(v / norm for v in con.a), con.c / norm, strict=False))
    res = margin(scaled, n_vars, all_strict=True, counter=counter)
    if res.margin is None or res.margin < 0:
        return None
    return res.margin  # the margin LP's own cap s ≤ 1 bounds it


def vertices(constraints: Sequence[Constraint], n_vars: int) -> list[tuple[Fraction, ...]]:
    """Vertices of the closed polyhedron, exactly; empty if it has none or is empty.

    A polyhedron containing a line has no vertices, and cdd then reports only a base point,
    so such output is discarded. cdd treats a fully homogeneous system as a cone and omits
    its apex; the always-true row ``1 ≥ 0`` makes the system inhomogeneous without changing the
    set, so the apex is reported.
    """
    rows = [[c.c, *c.a] for c in closure(constraints)]
    rows.append([_ONE, *([_ZERO] * n_vars)])
    mat = cdd.gmp.matrix_from_array(rows, rep_type=cdd.RepType.INEQUALITY)
    gen = cdd.gmp.copy_generators(cdd.gmp.polyhedron_from_matrix(mat))
    if gen.lin_set:
        return []
    return [tuple(Fraction(v) for v in row[1:]) for row in gen.array if row[0] == 1]
