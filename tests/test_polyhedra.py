from fractions import Fraction

from mangrove.polyhedra import Constraint, affine_dimension, is_nonempty, linf_inradius, margin

F = Fraction


def c(a: tuple[int, ...], b: int | Fraction, strict: bool) -> Constraint:
    return Constraint(tuple(F(v) for v in a), F(b), strict)


def test_vacuous_zero_rows_do_not_empty_a_set() -> None:
    # 0·x + 0 ≥ 0 holds everywhere (a dead neuron's inactive side).
    res = margin([c((0, 0), 0, False), c((1, 0), 1, False)], 2, all_strict=True)
    assert res.margin is not None
    assert res.margin > 0


def test_impossible_zero_rows_empty_a_set() -> None:
    assert is_nonempty([c((0, 0), 0, True)], 2) == (False, None)  # 0 > 0
    assert is_nonempty([c((0, 0), -1, False)], 2) == (False, None)  # -1 ≥ 0


def test_strictness_matters_for_emptiness() -> None:
    # x ≥ 0 and -x ≥ 0 is the line x = 0 (non-empty, lower-dimensional); x > 0 and -x ≥ 0 is empty.
    assert is_nonempty([c((1, 0), 0, False), c((-1, 0), 0, False)], 2)[0]
    assert not is_nonempty([c((1, 0), 0, True), c((-1, 0), 0, False)], 2)[0]
    res = margin([c((1, 0), 0, False), c((-1, 0), 0, False)], 2, all_strict=True)
    assert res.margin is not None
    assert res.margin <= 0


def test_witness_satisfies_constraints() -> None:
    cons = [c((1, 1), -1, True), c((-1, 0), 2, False), c((0, -1), 2, False)]
    ok, w = is_nonempty(cons, 2)
    assert ok
    assert w is not None
    assert all(k.holds(w) for k in cons)


def test_affine_dimension() -> None:
    square = [c((1, 0), 0, False), c((-1, 0), 1, False), c((0, 1), 0, False), c((0, -1), 1, False)]
    assert affine_dimension(square, 2) == 2
    assert affine_dimension([*square, c((0, -1), 0, False)], 2) == 1  # y = 0 edge
    assert affine_dimension([*square, c((-1, -1), 0, False)], 2) == 0  # the corner (0, 0)
    assert affine_dimension([*square, c((-1, 0), -2, False)], 2) == -1  # empty
    assert affine_dimension([], 3) == 3


def test_projected_dimension_of_a_lifted_set() -> None:
    # z = (x, y, u) with u = x + y: a 2D set in R^3 whose projection onto (x, y) is the square.
    square = [
        c((1, 0, 0), 0, False),
        c((-1, 0, 0), 1, False),
        c((0, 1, 0), 0, False),
        c((0, -1, 0), 1, False),
    ]
    lifted = [*square, c((1, 1, -1), 0, False), c((-1, -1, 1), 0, False)]
    assert affine_dimension(lifted, 3) == 2
    assert affine_dimension(lifted, 3, keep=2) == 2
    # Add x = y: the projection is the diagonal segment, dimension 1.
    diag = [*lifted, c((1, -1, 0), 0, False), c((-1, 1, 0), 0, False)]
    assert affine_dimension(diag, 3, keep=2) == 1
    # u free in [0, 1] over a point (0, 0): the lifted set is 1D, its projection a point.
    point = [
        c((1, 0, 0), 0, False),
        c((-1, 0, 0), 0, False),
        c((0, 1, 0), 0, False),
        c((0, -1, 0), 0, False),
        c((0, 0, 1), 0, False),
        c((0, 0, -1), 1, False),
    ]
    assert affine_dimension(point, 3) == 1
    assert affine_dimension(point, 3, keep=2) == 0


def test_linf_inradius() -> None:
    # The triangle x ≥ 0, y ≥ 0, x + y ≤ 1: the largest cube has half-width 1/4, centred (1/4, 1/4).
    tri = [c((1, 0), 0, False), c((0, 1), 0, False), c((-1, -1), 1, False)]
    assert linf_inradius(tri, 2) == F(1, 4)
    # A thin strip 0 ≤ y ≤ 10^-9 has inradius 5·10^-10, exactly.
    strip = [c((0, 1), 0, False), c((0, -1), F(1, 10**9), False)]
    assert linf_inradius(strip, 2) == F(1, 2 * 10**9)
    assert linf_inradius([c((0, 1), 0, False)], 2) == 1  # unbounded: capped
    assert linf_inradius([c((1, 0), -1, False), c((-1, 0), 0, False)], 2) is None  # empty
