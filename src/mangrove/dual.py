"""Irredundant tropical form of a network, and the subdivision dual to a tropical polynomial.

**Irredundant form without the monomial blow-up.** Expanding ``N = F − G`` as in
:mod:`mangrove.tropical` multiplies monomials at every layer, although few of them ever attain the
maximum. They can be read off the activation regions instead. With ``H``, ``K`` as there,

    neuron j active   (H_j > K_j):   F_j = H_j,  G_j = K_j,
    neuron j inactive (H_j ≤ K_j):   F_j = K_j,  G_j = K_j,

so by induction over the layers every ``F_j`` and ``G_j`` is *affine on each activation region*, and
the recursion gives its map there. A monomial is irredundant when it is the unique maximum on an
open set. Such a set meets some full-dimensional activation region in an open set, so the monomial
is the affine map of that region; conversely the map on a full-dimensional region attains the
maximum on an open set. Hence

    irredundant monomials of F = distinct affine maps of F on full-dimensional regions,

and no monomial that is later discarded is ever formed. The number of terms is at most R2.

**A bound on convex regions.** ``F`` and ``G`` are convex, so each is affine on convex cells, and
``F + G`` is affine exactly where both are. Its cells, counted by the distinct pairs (map of F, map
of G), are convex, ``N = F − G`` is affine on each, and each is a union of activation regions. So

    R3 ≤ (number of pairs) ≤ R2,

which can only tighten the upper bound R2 used for Definition 3.

**Duality.** Lift each exponent ``a_k`` to ``(a_k, c_k)`` and let ``P`` be the convex hull of the
lifted points plus the ray ``(0, −1)``. The upper facets of ``P`` project to the cells of a
polyhedral subdivision of the Newton polytope, dual to the tropical hypersurface, the set where the
maximum is attained at least twice (Maclagan and Sturmfels 2015, Prop. 3.1.6). An upper facet
``c ≤ β − ⟨x, a⟩`` says ``c_k + ⟨a_k, x⟩ ≤ β`` for all ``k``, with equality on the facet: ``x`` is a
vertex of the hypersurface, ``β`` the value there, and the points on the facet are the monomials
that tie.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction

import cdd
import cdd.gmp

from mangrove.exact import QMatrix
from mangrove.network import ExactMLP
from mangrove.polyhedra import rank
from mangrove.regions import Enumeration, Pattern
from mangrove.tropical import Exponent, TropicalPolynomial

__all__ = [
    "DualCell",
    "DualSubdivision",
    "IrredundantForm",
    "PlanarEdge",
    "decision_boundary",
    "dual_subdivision",
    "irredundant_forms",
    "planar_edges",
    "prune",
]

_ZERO = Fraction(0)
_ONE = Fraction(1)

type _Affine = tuple[tuple[tuple[Fraction, ...], ...], tuple[Fraction, ...]]


@dataclass(frozen=True, slots=True)
class IrredundantForm:
    """One output of a network as ``F − G`` on a domain, with irredundant monomials only.

    ``cells`` is the number of maximal cells on which ``F`` and ``G`` are both affine.
    """

    numerator: TropicalPolynomial
    denominator: TropicalPolynomial
    cells: int


def _split_signs(weight: QMatrix) -> tuple[QMatrix, QMatrix]:
    rows = weight.rows()
    return (
        QMatrix([[max(w, _ZERO) for w in row] for row in rows]),
        QMatrix([[max(-w, _ZERO) for w in row] for row in rows]),
    )


def _select(active: tuple[bool, ...], yes: QMatrix, no: QMatrix) -> QMatrix:
    pairs = zip(active, yes.rows(), no.rows(), strict=True)
    return QMatrix([a if on else b for on, a, b in pairs])


def _maps_on(
    signed: list[tuple[QMatrix, QMatrix, QMatrix]], n: int, pattern: Pattern
) -> tuple[_Affine, _Affine]:
    """The affine maps of all ``F_k`` and all ``G_k`` on the region with this pattern."""
    f_lin = QMatrix([[_ONE if i == j else _ZERO for j in range(n)] for i in range(n)])
    g_lin = QMatrix.zeros(n, n)
    f_off = g_off = QMatrix.zeros(n, 1)
    for depth, (pos, neg, bias) in enumerate(signed):
        h_lin, h_off = pos @ f_lin + neg @ g_lin, pos @ f_off + neg @ g_off + bias
        k_lin, k_off = neg @ f_lin + pos @ g_lin, neg @ f_off + pos @ g_off
        g_lin, g_off = k_lin, k_off
        if depth == len(pattern):  # the output layer has no ReLU
            f_lin, f_off = h_lin, h_off
        else:
            f_lin = _select(pattern[depth], h_lin, k_lin)
            f_off = _select(pattern[depth], h_off, k_off)
    return (f_lin.rows(), f_off.column_values()), (g_lin.rows(), g_off.column_values())


def irredundant_forms(net: ExactMLP, enum: Enumeration) -> tuple[IrredundantForm, ...]:
    """``F_k − G_k`` for every output ``k``, from the activation regions in ``enum``.

    The polynomials agree with those of :func:`mangrove.tropical.tropicalize` on ``enum.domain``, so
    everywhere if that is the whole space.
    """
    signed = [(*_split_signs(layer.weight), layer.bias) for layer in net.layers]
    n = net.input_dim
    maps = [_maps_on(signed, n, r.pattern) for r in enum.full_dimensional]
    forms = []
    for k in range(net.output_dim):
        pairs = {((f[0][k], f[1][k]), (g[0][k], g[1][k])) for f, g in maps}
        forms.append(
            IrredundantForm(
                _polynomial(n, {f for f, _ in pairs}),
                _polynomial(n, {g for _, g in pairs}),
                len(pairs),
            )
        )
    return tuple(forms)


def _polynomial(n: int, monomials: set[tuple[Exponent, Fraction]]) -> TropicalPolynomial:
    terms = dict(monomials)
    # Two maxima on open sets cannot be parallel: the one with the larger constant wins everywhere.
    if len(terms) != len(monomials):
        raise AssertionError("parallel monomials both attain the maximum")
    return TropicalPolynomial(n, terms)


def _lifted(poly: TropicalPolynomial) -> list[list[Fraction]]:
    """Generators of ``P``: one point per monomial, then the downward ray."""
    rows = [[_ONE, *a, c] for a, c in poly.terms.items()]
    rows.append([_ZERO, *([_ZERO] * poly.n_vars), -_ONE])
    return rows


def prune(poly: TropicalPolynomial) -> TropicalPolynomial:
    """The same function with redundant monomials removed, whatever the polynomial's origin.

    The irredundant monomials are the vertices of ``P``: the normal cone of a vertex is
    full-dimensional, and its interior consists of the ``(x, 1)``, up to scale, at which that
    monomial is the unique maximum.
    """
    mat = cdd.gmp.matrix_from_array(_lifted(poly), rep_type=cdd.RepType.GENERATOR)
    cdd.gmp.matrix_canonicalize(mat)
    points = (row for row in mat.array if row[0] != 0)
    return TropicalPolynomial(
        poly.n_vars, {tuple(Fraction(v) for v in r[1:-1]): Fraction(r[-1]) for r in points}
    )


@dataclass(frozen=True, slots=True)
class DualCell:
    """A maximal cell of the dual subdivision and the part of the hypersurface it is dual to.

    ``exponents`` are the vertices of the cell, the irredundant monomials that tie at ``point``;
    ``value`` is the polynomial there.
    """

    point: tuple[Fraction, ...]
    value: Fraction
    exponents: frozenset[Exponent]


@dataclass(frozen=True, slots=True)
class DualSubdivision:
    """The regular subdivision of a Newton polytope induced by the coefficients.

    ``polynomial`` has irredundant monomials only, and these are the vertices of the subdivision.
    When ``dimension`` is below the number of variables, the function is constant along the
    orthogonal complement of the polytope's span, the hypersurface has no vertices, and each
    ``point`` is one point of the affine subspace dual to its cell.
    """

    polynomial: TropicalPolynomial
    dimension: int
    cells: tuple[DualCell, ...]


def dual_subdivision(poly: TropicalPolynomial) -> DualSubdivision:
    """Maximal cells of the dual subdivision, exactly (double description with ``cdd.gmp``)."""
    reduced = prune(poly)
    exponents = list(reduced.terms)
    base = exponents[0]
    directions = [[x - y for x, y in zip(a, base, strict=True)] for a in exponents[1:]]
    mat = cdd.gmp.matrix_from_array(_lifted(reduced), rep_type=cdd.RepType.GENERATOR)
    hull = cdd.gmp.polyhedron_from_matrix(mat)
    facets = cdd.gmp.copy_inequalities(hull)
    incidence = cdd.gmp.copy_incidence(hull)
    cells = []
    for i, (row, on_facet) in enumerate(zip(facets.array, incidence, strict=True)):
        slope = Fraction(row[-1])
        if i in facets.lin_set or slope == 0:  # a side of P, or a direction it does not span
            continue
        # b + ⟨u, a⟩ + v·c ≥ 0 with v < 0 reads c ≤ β − ⟨x, a⟩ for β = −b/v and x = u/v.
        cells.append(
            DualCell(
                point=tuple(Fraction(u) / slope for u in row[1:-1]),
                value=-Fraction(row[0]) / slope,
                exponents=frozenset(exponents[k] for k in on_facet if k < len(exponents)),
            )
        )
    cells.sort(key=lambda cell: cell.point)
    return DualSubdivision(reduced, rank(directions, poly.n_vars), tuple(cells))


@dataclass(frozen=True, slots=True)
class PlanarEdge:
    """An edge of a tropical curve: ``start + t·direction`` for ``0 ≤ t ≤ 1``, or ``t ≥ 0`` if it is
    ``unbounded``. ``monomials`` are the two that tie along it, the ends of its dual edge."""

    start: tuple[Fraction, ...]
    direction: tuple[Fraction, Fraction]
    unbounded: bool
    monomials: tuple[Exponent, Exponent]


def convex_ring(points: Iterable[Exponent]) -> tuple[Exponent, ...]:
    """The vertices of a convex polygon in counter-clockwise order, by exact comparisons.

    The chord from the lexicographically first vertex to the last splits the others into a lower
    chain, traversed in ascending order, and an upper one, traversed back.
    """
    ordered = sorted(points)
    first, last = ordered[0], ordered[-1]
    dx, dy = last[0] - first[0], last[1] - first[1]
    inner = ordered[1:-1]
    below = [p for p in inner if dx * (p[1] - first[1]) < dy * (p[0] - first[0])]
    above = [p for p in inner if dx * (p[1] - first[1]) > dy * (p[0] - first[0])]
    return (first, *below, last, *reversed(above))


def planar_edges(sub: DualSubdivision) -> tuple[PlanarEdge, ...]:
    """The tropical curve dual to a subdivision of a polygon.

    An edge shared by two cells is dual to the segment between their points. An edge on the boundary
    of the Newton polygon is dual to a ray along the polygon's outer normal there, because far out
    in direction ``u`` the maximum is attained by the monomials maximising ``⟨a, u⟩``.
    """
    if sub.polynomial.n_vars != 2 or sub.dimension != 2:  # noqa: PLR2004 (a plane curve)
        raise ValueError("needs two variables and a two-dimensional Newton polygon")
    sides: dict[frozenset[Exponent], list[tuple[DualCell, Exponent, Exponent]]] = defaultdict(list)
    for cell in sub.cells:
        ring = convex_ring(cell.exponents)
        for a, b in zip(ring, ring[1:] + ring[:1], strict=True):
            sides[frozenset((a, b))].append((cell, a, b))
    edges = []
    for shared in sides.values():
        cell, a, b = shared[0]
        if len(shared) == 1:
            direction = (b[1] - a[1], a[0] - b[0])
        else:
            other = shared[1][0].point
            direction = (other[0] - cell.point[0], other[1] - cell.point[1])
        edges.append(PlanarEdge(cell.point, direction, len(shared) == 1, (a, b)))
    return tuple(edges)


def decision_boundary(form: IrredundantForm) -> tuple[PlanarEdge, ...]:
    """Where ``F − G`` changes sign, as edges of the tropical curve of ``max(F, G)`` (two inputs).

    Zhang, Naitzat and Lim (2018, Prop. 6.1) show that the boundary ``F = G`` lies in that curve. It
    is the part where a monomial of ``F`` meets one of ``G``: on each side of such an edge one of
    them is the unique maximum, so the sign changes, and conversely. Points where ``F = G``
    without a change of sign are not included.
    """
    f, g = form.numerator, form.denominator
    joint = f.tropical_add(g, budget=f.monomial_count + g.monomial_count)
    if any(g.terms.get(a) == c for a, c in prune(joint).terms.items() if f.terms.get(a) == c):
        raise ValueError("the network is zero on an open set, so its boundary is not a curve")

    def from_f(a: Exponent) -> bool:
        return f.terms.get(a) == joint.terms[a]

    edges = planar_edges(dual_subdivision(joint))
    return tuple(e for e in edges if from_f(e.monomials[0]) != from_f(e.monomials[1]))
