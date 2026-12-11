"""The exact region oracle against references that do not share its code path (decision 005)."""

from __future__ import annotations

from fractions import Fraction
from itertools import combinations, product
from math import comb

import flint
import pytest

from _reference import brute_force_patterns, regions_1d, seeded_torch_mlp
from mangrove.exact import QMatrix
from mangrove.network import ExactMLP, Layer
from mangrove.polyhedra import Constraint
from mangrove.regions import Domain, TractabilityLimit, count_regions, enumerate_regions
from mangrove.subspace import Neighbourhood, random_directions

F = Fraction


def mlp(weights: list[list[list[float]]], biases: list[list[float]]) -> ExactMLP:
    return ExactMLP.from_float_parameters(weights, biases)


def assert_chain(c: object) -> None:
    r1, r2, r4, r5, r6 = (getattr(c, k) for k in ("r1", "r2", "r4", "r5", "r6"))
    assert r6 <= r5 <= r4 <= r2 <= r1  # Stargalla et al., Thm 3.6 (R3 lies between R4 and R2)


# -- hand-worked networks ------------------------------------------------------------------------


def _stargalla() -> ExactMLP:
    """f(x, y) = max(-y, min(0, -x)) = -relu(x) + relu(relu(x) - relu(y) + relu(-y)).

    Worked by hand: activation regions are the four open quadrants (the first split by y = x),
    giving 5 full-dimensional regions, plus the rays {x > 0, y = 0} and {x ≤ 0, y = 0}, which
    carry patterns of their own: R1 = 7, R2 = 5. The function has three affine pieces -y, 0, -x,
    each connected: R4 = R5 = R6 = 3. These are the values in Stargalla et al.'s Figure 1.
    """
    # Layer 1: h = (relu(x), relu(y), relu(-y)).
    # Layer 2: k = relu(h1 - h2 + h3) and the pass-through
    # relu(h1) = h1. Output: -h1 + k.
    return mlp(
        [[[1, 0], [0, 1], [0, -1]], [[1, -1, 1], [1, 0, 0]], [[1, -1]]],
        [[0, 0, 0], [0, 0], [0]],
    )


@pytest.mark.parametrize("domain", [Domain.whole_space(2), Domain.box(2)])
def test_stargalla_figure_1_counts(domain: Domain) -> None:
    net = _stargalla()
    for x in product([F(-2), F(-1, 3), F(0), F(1, 2), F(3)], repeat=2):
        assert net(list(x))[0] == max(-x[1], min(F(0), -x[0]))
    c = count_regions(net, domain)
    assert (c.r1, c.r2, c.r4, c.r5, c.r6) == (7, 5, 3, 3, 3)
    assert c.r3_bounds == (3, 5)


def two_cones() -> ExactMLP:
    """f = min(relu(x), relu(-y)) + min(relu(-x), relu(y)), with min(a, b) = a - relu(a - b).

    f = 0 exactly on the closed quadrants {x, y ≥ 0} and {x, y ≤ 0}, which touch only at the
    origin. The other pieces are x, -y (fourth quadrant) and -x, y (second quadrant). So R6 = 5
    (one zero piece), R5 = 5 (the two zero cones form one closed connected set), and R4 = 6 (as open
    sets they are disconnected). This is the example Lezeau et al. use (their Fig. 2).
    """
    # Layer 1: a = relu(x), b = relu(-y), c = relu(-x), d = relu(y).
    # Layer 2: relu(a - b), relu(c - d), relu(a) = a, relu(c) = c.
    # Output: a - relu(a - b) + c - relu(c - d).
    return mlp(
        [
            [[1, 0], [0, -1], [-1, 0], [0, 1]],
            [[1, -1, 0, 0], [0, 0, 1, -1], [1, 0, 0, 0], [0, 0, 1, 0]],
            [[-1, -1, 1, 1]],
        ],
        [[0, 0, 0, 0], [0, 0, 0, 0], [0]],
    )


def test_two_cones_separate_definitions_4_and_5() -> None:
    net = two_cones()
    for x in product([F(-2), F(-1, 3), F(0), F(1, 2), F(3)], repeat=2):
        expected = min(max(x[0], F(0)), max(-x[1], F(0))) + min(max(-x[0], F(0)), max(x[1], F(0)))
        assert net(list(x))[0] == expected
    c = count_regions(net, Domain.whole_space(2))
    assert (c.r4, c.r5, c.r6) == (6, 5, 5)
    assert_chain(c)


# -- independent references ----------------------------------------------------------------------


@pytest.mark.parametrize("widths", [(1, 4, 1), (1, 5, 3, 1), (1, 3, 3, 3, 2), (1, 6, 1)])
@pytest.mark.parametrize("seed", range(4))
def test_matches_independent_1d_algorithm(widths: tuple[int, ...], seed: int) -> None:
    net = ExactMLP.from_torch(seeded_torch_mlp(widths, seed))
    c = count_regions(net, Domain.box(1))
    ref = regions_1d(net, F(-1), F(1))
    assert {"r1": c.r1, "r2": c.r2, "r4": c.r4, "r5": c.r5, "r6": c.r6} == ref


@pytest.mark.parametrize("widths", [(2, 3, 2, 1), (2, 2, 2, 2, 1), (3, 3, 2, 1)])
@pytest.mark.parametrize("seed", range(3))
def test_matches_brute_force_over_patterns(widths: tuple[int, ...], seed: int) -> None:
    net = ExactMLP.from_torch(seeded_torch_mlp(widths, seed))
    domain = Domain.box(widths[0])
    enum = enumerate_regions(net, domain)
    found, full = brute_force_patterns(net, domain)
    assert {r.pattern for r in enum.regions} == found
    assert {r.pattern for r in enum.full_dimensional} == full
    assert len(enum.regions) == len(found)  # one region per pattern


def _in_general_position(net: ExactMLP) -> bool:
    """Exactly: any k ≤ n hyperplanes meet in a flat of dimension n - k; no n + 1 of them meet."""
    layer = net.layers[0]
    w = layer.weight.rows()
    b = layer.bias.column_values()
    n = net.input_dim

    def rank(rows: list[list[Fraction]]) -> int:
        flat = [flint.fmpq(v.numerator, v.denominator) for r in rows for v in r]
        return int(flint.fmpq_mat(len(rows), len(rows[0]), flat).rank())

    for k in range(1, min(len(w), n) + 1):
        for s in combinations(range(len(w)), k):
            if rank([list(w[i]) for i in s]) != k:
                return False
    for s in combinations(range(len(w)), n + 1):
        if rank([[*w[i], b[i]] for i in s]) != n + 1:
            return False
    return True


@pytest.mark.parametrize(("n", "width"), [(2, 4), (2, 6), (3, 5), (3, 6), (4, 6)])
@pytest.mark.parametrize("seed", range(3))
def test_one_hidden_layer_matches_zaslavsky(n: int, width: int, seed: int) -> None:
    net = ExactMLP.from_torch(seeded_torch_mlp((n, width, 1), seed))
    assert _in_general_position(net)
    c = count_regions(net, Domain.whole_space(n))
    assert c.r2 == sum(comb(width, i) for i in range(n + 1))
    # In general position every lower-dimensional face shares its pattern with the cell on its
    # non-positive side, so no extra activation regions appear.
    assert c.r1 == c.r2


# -- degenerate networks: no genericity assumption ----------------------------------------------


def test_three_concurrent_lines() -> None:
    # x = 0, y = 0, x = y all pass through the origin: 6 sectors instead of the generic 7.
    net = mlp([[[1, 0], [0, 1], [1, -1]], [[1, 1, 1]]], [[0, 0, 0], [0]])
    c = count_regions(net, Domain.whole_space(2))
    assert c.r2 == 6
    assert_chain(c)


def test_duplicated_and_scaled_neurons_change_nothing() -> None:
    base = mlp([[[1, 2], [-1, 1]], [[1, -1]]], [[0.5, 0], [0]])
    dup = mlp([[[1, 2], [-1, 1], [1, 2], [2, 4]], [[1, -1, 0, 0]]], [[0.5, 0, 0.5, 1], [0]])
    for d in (Domain.whole_space(2), Domain.box(2)):
        cb, cd = count_regions(base, d), count_regions(dup, d)
        assert (cb.r2, cb.r4, cb.r5, cb.r6) == (cd.r2, cd.r4, cd.r5, cd.r6)


def test_dead_and_always_active_neurons() -> None:
    net = mlp([[[0, 0], [0, 0], [1, 0]], [[1, 1, 1]]], [[0, 1, 0], [0]])
    c = count_regions(net, Domain.box(2))
    assert (c.r1, c.r2) == (2, 2)  # only x = 0 splits the box


# -- invariances ---------------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(3))
def test_permuting_hidden_neurons_changes_no_count(seed: int) -> None:
    net = ExactMLP.from_torch(seeded_torch_mlp((2, 4, 3, 1), seed))
    first, second, out = net.layers
    perm = (2, 0, 3, 1)
    w1 = QMatrix([list(first.weight.rows()[i]) for i in perm])
    b1 = QMatrix.column(first.bias.column_values()[i] for i in perm)
    w2 = QMatrix([[row[i] for i in perm] for row in second.weight.rows()])
    permuted = ExactMLP((Layer(w1, b1), Layer(w2, second.bias), out))
    a, b = count_regions(net, Domain.box(2)), count_regions(permuted, Domain.box(2))
    assert (a.r1, a.r2, a.r4, a.r5, a.r6) == (b.r1, b.r2, b.r4, b.r5, b.r6)


@pytest.mark.parametrize("seed", range(3))
def test_positive_rescaling_changes_no_count(seed: int) -> None:
    # relu(c z) = c relu(z) for c > 0, so scaling neuron j by c and its outgoing weights by 1/c
    # leaves the function and every activation pattern unchanged.
    net = ExactMLP.from_torch(seeded_torch_mlp((2, 3, 1), seed))
    first, out = net.layers
    c = (F(3), F(1, 5), F(7, 2))
    w1 = QMatrix([[c[i] * v for v in row] for i, row in enumerate(first.weight.rows())])
    b1 = QMatrix.column(c[i] * v for i, v in enumerate(first.bias.column_values()))
    w2 = QMatrix([[v / c[i] for i, v in enumerate(row)] for row in out.weight.rows()])
    scaled = ExactMLP((Layer(w1, b1), Layer(w2, out.bias)))
    a, b = count_regions(net, Domain.box(2)), count_regions(scaled, Domain.box(2))
    assert (a.r1, a.r2, a.r4, a.r5, a.r6) == (b.r1, b.r2, b.r4, b.r5, b.r6)


@pytest.mark.parametrize("widths", [(2, 5, 1), (2, 4, 4, 1), (3, 4, 3, 2)])
@pytest.mark.parametrize("seed", range(3))
def test_definition_chain_on_random_networks(widths: tuple[int, ...], seed: int) -> None:
    c = count_regions(ExactMLP.from_torch(seeded_torch_mlp(widths, seed)), Domain.box(widths[0]))
    assert_chain(c)
    assert c.r3_bounds is not None
    assert c.r3_bounds[0] <= c.r3_bounds[1]


# -- domains -------------------------------------------------------------------------------------


def _explicit_l1_ball(p: int, r: Fraction) -> Domain:
    cons = tuple(
        Constraint(tuple(F(-s) for s in signs), r, strict=False)
        for signs in product([1, -1], repeat=p)
    )
    return Domain(f"l1-explicit({p})", p, 0, cons)


@pytest.mark.parametrize("p", [2, 3])
@pytest.mark.parametrize("seed", range(3))
def test_lifted_l1_ball_equals_explicit_facets(p: int, seed: int) -> None:
    net = ExactMLP.from_torch(seeded_torch_mlp((p, 6, 4, 1), seed))
    r = F(1, 2)
    lifted = enumerate_regions(net, Domain.l1_ball(p, r))
    explicit = enumerate_regions(net, _explicit_l1_ball(p, r))
    assert {x.pattern for x in lifted.regions} == {x.pattern for x in explicit.regions}
    assert {x.pattern for x in lifted.full_dimensional} == {
        x.pattern for x in explicit.full_dimensional
    }
    a = count_regions(net, Domain.l1_ball(p, r))
    b = count_regions(net, _explicit_l1_ball(p, r))
    assert (a.r1, a.r2, a.r4, a.r5, a.r6) == (b.r1, b.r2, b.r4, b.r5, b.r6)


def test_two_cones_inside_a_lifted_ball() -> None:
    # The cones meet at the origin, the centre of the ball, so the counts match R^2.
    c = count_regions(two_cones(), Domain.l1_ball(2, F(1)))
    assert (c.r4, c.r5, c.r6) == (6, 5, 5)


def test_two_cones_in_a_ball_that_misses_the_apex() -> None:
    # Restricting to a ball around (1/2, 1/2) of radius 1/4 leaves only the first quadrant: f = 0
    # on one region. Checked through the local network, i.e. f(x0 + t).
    hood = Neighbourhood((F(1, 2), F(1, 2)), QMatrix([[F(1), F(0)], [F(0), F(1)]]), F(1, 4))
    c = count_regions(hood.local_network(two_cones()), Domain.l1_ball(2, hood.radius))
    assert (c.r4, c.r5, c.r6) == (c.r2, c.r2, 1)


@pytest.mark.parametrize("seed", range(4))
def test_cutting_neurons_of_one_layer_match_box_vertex_signs(seed: int) -> None:
    # A hyperplane w·x + b = 0 cuts the open box exactly when the affine function takes both signs
    # at the box's vertices (its extremes over the box are attained at vertices).
    net = ExactMLP.from_torch(seeded_torch_mlp((3, 6, 1), seed))
    enum = enumerate_regions(net, Domain.box(3), lower_dimensional=False)
    w = net.layers[0].weight.rows()
    b = net.layers[0].bias.column_values()
    expected = set()
    for j in range(len(w)):
        vals = [
            sum((wi * vi for wi, vi in zip(w[j], v, strict=True)), b[j])
            for v in product([F(-1), F(1)], repeat=3)
        ]
        if min(vals) < 0 < max(vals):
            expected.add((0, j))
    assert enum.cutting_neurons == expected


@pytest.mark.parametrize("seed", range(3))
def test_local_regions_are_regions_of_the_full_network(seed: int) -> None:
    # The restricted network computes N(x0 + D t), so a pattern of the local network at t must be
    # the full network's pattern at x0 + D t. Checked at every region's witness, including the
    # lower-dimensional ones, where an off-by-one in strictness would show.
    net = ExactMLP.from_torch(seeded_torch_mlp((8, 6, 5, 1), seed))
    centre = tuple(F(k - 3, 7) for k in range(8))
    hood = Neighbourhood(centre, random_directions(8, 3, seed), F(1, 2))
    enum = enumerate_regions(hood.local_network(net), Domain.l1_ball(3, hood.radius))
    d = hood.directions.rows()
    for region in enum.regions:
        t = region.witness[: hood.dim]
        assert sum(abs(v) for v in t) <= hood.radius
        x = [
            c + sum((dij * tj for dij, tj in zip(row, t, strict=True)), F(0))
            for c, row in zip(centre, d, strict=True)
        ]
        assert net.activation_pattern(x) == region.pattern


def test_limits_raise() -> None:
    net = ExactMLP.from_torch(seeded_torch_mlp((2, 8, 8, 1), 0))
    with pytest.raises(TractabilityLimit):
        enumerate_regions(net, Domain.box(2), max_regions=3)
