"""The irredundant form and the dual subdivision, against independent references."""

from fractions import Fraction
from itertools import combinations, pairwise

import matplotlib.pyplot as plt
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from _reference import rationals, seeded_torch_mlp
from mangrove.dual import (
    DualSubdivision,
    PlanarEdge,
    decision_boundary,
    dual_subdivision,
    irredundant_forms,
    planar_edges,
    prune,
)
from mangrove.examples import (
    concurrent_lines,
    dead_neurons,
    duplicated_neurons,
    stargalla_figure_1,
    two_cones,
)
from mangrove.network import ExactMLP
from mangrove.plot.palette import LIGHT
from mangrove.plot.regions import region_geometry
from mangrove.plot.tropical import tropical_figure
from mangrove.regions import Domain, count_regions, enumerate_regions
from mangrove.tropical import TropicalPolynomial, newton_polytope_vertices, tropicalize

F = Fraction
type Point = tuple[Fraction, ...]

HAND_CASES = [stargalla_figure_1, two_cones, concurrent_lines, duplicated_neurons, dead_neurons]


def _forms(net: ExactMLP, domain: Domain | None = None):  # type: ignore[no-untyped-def]
    domain = domain or Domain.whole_space(net.input_dim)
    return irredundant_forms(net, enumerate_regions(net, domain, lower_dimensional=False))


def _tying(poly: TropicalPolynomial, x: Point) -> frozenset[Point]:
    values = {a: c + sum(p * q for p, q in zip(a, x, strict=True)) for a, c in poly.terms.items()}
    top = max(values.values())
    return frozenset(a for a, v in values.items() if v == top)


def _vertices_by_cramer(poly: TropicalPolynomial) -> set[Point]:
    """Hypersurface vertices in the plane: solve every triple of monomials, keep maximal ties."""
    found: set[Point] = set()
    for (a, p), (b, q), (c, r) in combinations(poly.terms.items(), 3):
        (a1, a2), (b1, b2) = [(u[0] - c[0], u[1] - c[1]) for u in (a, b)]
        det = a1 * b2 - a2 * b1
        if det == 0:
            continue
        s, t = r - p, r - q
        x = ((s * b2 - a2 * t) / det, (a1 * t - s * b1) / det)
        if {a, b, c} <= _tying(poly, x):
            found.add(x)
    return found


def _area(points: frozenset[Point]) -> Fraction:
    """Area of the convex hull (monotone chain and shoelace)."""

    def chain(pts: list[Point]) -> list[Point]:
        out: list[Point] = []
        for p in pts:
            while len(out) > 1 and (
                (out[-1][0] - out[-2][0]) * (p[1] - out[-2][1])
                - (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0])
                <= 0
            ):
                out.pop()
            out.append(p)
        return out[:-1]

    pts = sorted(points)
    ring = chain(pts) + chain(pts[::-1])
    return sum((p[0] * q[1] - p[1] * q[0] for p, q in pairwise([*ring, *ring[:1]])), F(0)) / 2


def _clip(edge: PlanarEdge, h: Fraction) -> Fraction:
    """Rational length ``|Δx| + |Δy|`` of the edge inside ``[-h, h]^2``; additive along a line."""
    lo, hi = F(0), None if edge.unbounded else F(1)
    for s, d in zip(edge.start, edge.direction, strict=True):
        if d == 0:
            if not -h <= s <= h:
                return F(0)
            continue
        near, far = sorted(((-h - s) / d, (h - s) / d))
        lo, hi = max(lo, near), far if hi is None else min(hi, far)
    assert hi is not None
    return max(hi - lo, F(0)) * sum(abs(d) for d in edge.direction)


def _check_duality(sub: DualSubdivision) -> None:
    poly = sub.polynomial
    for cell in sub.cells:
        assert poly(cell.point) == cell.value
        assert _tying(poly, cell.point) == cell.exponents
    if poly.n_vars == 2 and sub.dimension == 2:
        assert {c.point for c in sub.cells} == _vertices_by_cramer(poly)
        assert len({c.point for c in sub.cells}) == len(sub.cells)
        # The cells tile the Newton polygon: their areas add up to its area.
        assert sum(_area(c.exponents) for c in sub.cells) == _area(frozenset(poly.terms))


@pytest.mark.parametrize("make", HAND_CASES)
def test_irredundant_form_is_the_pruned_expansion_on_degenerate_networks(make) -> None:  # type: ignore[no-untyped-def]
    net = make()
    for form, (f, g) in zip(_forms(net), tropicalize(net), strict=True):
        assert form.numerator == prune(f)
        assert form.denominator == prune(g)
        _check_duality(dual_subdivision(f))
        _check_duality(dual_subdivision(g))


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("widths", [(1, 4, 1), (2, 5, 1), (2, 3, 2), (2, 3, 2, 1), (3, 4, 1)])
def test_irredundant_form_is_the_pruned_expansion(widths: tuple[int, ...], seed: int) -> None:
    net = ExactMLP.from_torch(seeded_torch_mlp(widths, seed=seed))
    for form, (f, g) in zip(_forms(net), tropicalize(net), strict=True):
        assert form.numerator == prune(f)
        assert form.denominator == prune(g)
        assert newton_polytope_vertices(form.numerator) == newton_polytope_vertices(f)
        _check_duality(dual_subdivision(form.numerator))
        _check_duality(dual_subdivision(form.denominator))


@settings(max_examples=30, deadline=None)
@given(x=st.lists(rationals(), min_size=2, max_size=2))
def test_deeper_network_equals_its_irredundant_form(x: list[Fraction]) -> None:
    net = ExactMLP.from_torch(seeded_torch_mlp((2, 5, 5, 2), seed=3))
    for form, y in zip(_forms(net), net(x), strict=True):
        assert form.numerator(x) - form.denominator(x) == y


def test_form_on_a_box_agrees_there() -> None:
    net = ExactMLP.from_torch(seeded_torch_mlp((2, 6, 1), seed=1))
    (local,), (whole,) = _forms(net, Domain.box(2)), _forms(net)
    assert set(local.numerator.terms) <= set(whole.numerator.terms)
    for x in [(F(i, 4), F(j, 4)) for i in range(-4, 5) for j in range(-4, 5)]:
        assert local.numerator(x) - local.denominator(x) == net(x)[0]


@pytest.mark.parametrize("seed", range(5))
def test_cells_bound_the_region_counts(seed: int) -> None:
    # N is affine on every cell and cells are unions of activation regions: R4 ≤ R3 ≤ cells ≤ R2.
    net = ExactMLP.from_torch(seeded_torch_mlp((2, 3, 3, 1), seed=seed))
    domain = Domain.whole_space(2)
    counts = count_regions(net, domain, lower_dimensional=False)
    (form,) = _forms(net)
    assert counts.r4 <= form.cells <= counts.r2
    assert max(form.numerator.monomial_count, form.denominator.monomial_count) <= form.cells


def test_hand_worked_subdivision() -> None:
    # max(0, x, y, x + y − 1): the unit square, cut along the diagonal from (1,0) to (0,1), because
    # lifting (1,1) to −1 < 0 + 0 − 0 bends it down. Vertices: 0 = x = y, and x = y = x + y − 1.
    poly = TropicalPolynomial(
        2, {(F(0), F(0)): F(0), (F(1), F(0)): F(0), (F(0), F(1)): F(0), (F(1), F(1)): F(-1)}
    )
    sub = dual_subdivision(poly)
    assert [(c.point, c.value) for c in sub.cells] == [((F(0), F(0)), F(0)), ((F(1), F(1)), F(1))]
    assert sub.cells[0].exponents & sub.cells[1].exponents == {(F(1), F(0)), (F(0), F(1))}
    _check_duality(sub)


def test_prune_drops_monomials_below_or_on_the_hull() -> None:
    # In one variable: x ↦ max(0, x/2, x, x − 5, 2x − 1). x/2 only touches the maximum at 0.
    terms: dict[Point, Fraction]
    terms = {(F(0),): F(0), (F(1, 2),): F(0), (F(1),): F(0), (F(3, 2),): F(-5), (F(2),): F(-1)}
    assert set(prune(TropicalPolynomial(1, terms)).terms) == {(F(0),), (F(1),), (F(2),)}


def test_lower_dimensional_newton_polytope() -> None:
    # relu(x + y) does not vary along (1, −1), so its Newton polytope is a segment.
    poly = TropicalPolynomial(2, {(F(0), F(0)): F(0), (F(1), F(1)): F(0)})
    sub = dual_subdivision(poly)
    assert sub.dimension == 1
    (cell,) = sub.cells
    assert cell.exponents == set(poly.terms)
    assert sum(cell.point) == 0
    constant = dual_subdivision(TropicalPolynomial.constant(2, 3))
    assert constant.dimension == 0
    assert [c.value for c in constant.cells] == [3]


@pytest.mark.parametrize("seed", range(3))
def test_curve_edges_carry_exactly_their_two_monomials(seed: int) -> None:
    net = ExactMLP.from_torch(seeded_torch_mlp((2, 4, 3, 1), seed=seed))
    (form,) = _forms(net)
    for poly in (form.numerator, form.denominator):
        sub = dual_subdivision(poly)
        if sub.dimension < 2:
            with pytest.raises(ValueError, match="two-dimensional"):
                planar_edges(sub)
            continue
        edges = planar_edges(sub)
        for e in edges:
            for t in [F(1, 3), F(1, 2), *([F(5), F(1000)] if e.unbounded else [])]:
                x = tuple(s + t * d for s, d in zip(e.start, e.direction, strict=True))
                assert _tying(sub.polynomial, x) == set(e.monomials)
        # Euler's formula for the subdivided polygon: vertices − edges + cells = 1.
        assert len(sub.polynomial.terms) - len(edges) + len(sub.cells) == 1


@pytest.mark.parametrize("widths", [(2, 5, 1), (2, 4, 4, 1)])
@pytest.mark.parametrize("seed", range(6))
def test_decision_boundary_matches_the_region_geometry(widths: tuple[int, ...], seed: int) -> None:
    # region_geometry intersects f = 0 with each activation region; it never sees F or G.
    net = ExactMLP.from_torch(seeded_torch_mlp(widths, seed=seed))
    h = F(3)
    (form,) = _forms(net)
    edges = decision_boundary(form)
    for e in edges:
        assert net([s + d / 2 for s, d in zip(e.start, e.direction, strict=True)]) == (F(0),)
    segments = region_geometry(net, h).boundary
    total = sum((abs(p[0] - q[0]) + abs(p[1] - q[1]) for p, q in segments), F(0))
    assert sum((_clip(e, h) for e in edges), F(0)) == total


def test_decision_boundary_cases_are_not_vacuous() -> None:
    nets = [ExactMLP.from_torch(seeded_torch_mlp((2, 5, 1), seed=s)) for s in range(6)]
    assert sum(bool(decision_boundary(_forms(net)[0])) for net in nets) >= 3


def test_decision_boundary_rejects_a_network_that_is_zero_on_an_open_set() -> None:
    net = ExactMLP.from_float_parameters([[[1.0, 0.0], [0.0, 1.0]], [[1.0, -1.0]]], [[0, 0], [0]])
    with pytest.raises(ValueError, match="zero on an open set"):
        decision_boundary(_forms(net)[0])


def test_tropical_figure_draws_every_cell() -> None:
    (form,) = _forms(ExactMLP.from_torch(seeded_torch_mlp((2, 5, 1), seed=0)))
    poly = max(form.numerator, form.denominator, key=lambda p: p.monomial_count)
    sub = dual_subdivision(poly)
    fig = tropical_figure((("P", poly),), LIGHT, caption="test", half_width=F(50))
    polygon, curve = fig.axes
    assert len(polygon.patches) == len(sub.cells)
    assert len(curve.lines) == len(planar_edges(sub))
    plt.close(fig)
