from __future__ import annotations

import random
from fractions import Fraction as Q
from itertools import pairwise

import pytest

from mangrove.exact import QMatrix
from mangrove.network import ExactMLP, Layer
from mangrove.regions import Domain, enumerate_regions
from mangrove.rounding import disagreement_area, quantise, side_by_side


def one_neuron(w: tuple[Q, Q], c: Q) -> ExactMLP:
    """f(x) = relu(w · x + c): positive exactly on one side of a line."""
    return ExactMLP(
        (
            Layer(QMatrix([list(w)]), QMatrix.column([c])),
            Layer(QMatrix([[Q(1)]]), QMatrix.column([Q(0)])),
        )
    )


def generic(rng: random.Random, widths: tuple[int, ...]) -> ExactMLP:
    def q() -> Q:
        return Q(rng.randint(-999, 999), 1000)

    return ExactMLP(
        tuple(
            Layer(
                QMatrix([[q() for _ in range(n)] for _ in range(m)]),
                QMatrix.column([q() / 2 for _ in range(m)]),
            )
            for n, m in pairwise(widths)
        )
    )


def test_a_strip() -> None:
    # x1 > 1/4 against x1 > -1/2: they disagree on -1/2 < x1 <= 1/4, a strip 3/4 wide and 2 tall.
    a = one_neuron((Q(1), Q(0)), Q(-1, 4))
    b = one_neuron((Q(1), Q(0)), Q(1, 2))
    assert disagreement_area(a, b) == Q(3, 2)


def test_two_triangles() -> None:
    # x1 > x2 against x1 > x2/2: between the two lines, a triangle of area 1/4 above the
    # x1-axis and one below.
    a = one_neuron((Q(1), Q(-1)), Q(0))
    b = one_neuron((Q(1), Q(-1, 2)), Q(0))
    assert disagreement_area(a, b) == Q(1, 2)


@pytest.mark.parametrize("widths", [(2, 4, 1), (2, 3, 3, 1)])
def test_symmetric_and_zero_on_itself(widths: tuple[int, ...]) -> None:
    a = generic(random.Random(str(widths)), widths)
    b = quantise(a, 3)
    assert disagreement_area(a, a) == 0
    assert disagreement_area(a, b) == disagreement_area(b, a)


def test_reordering_neurons_changes_nothing() -> None:
    a = generic(random.Random(1), (2, 4, 1))
    order = [2, 0, 3, 1]
    first, last = a.layers
    w, b = first.weight.rows(), first.bias.rows()
    permuted = ExactMLP(
        (
            Layer(QMatrix([w[i] for i in order]), QMatrix([b[i] for i in order])),
            Layer(QMatrix([[last.weight.rows()[0][i] for i in order]]), last.bias),
        )
    )
    assert disagreement_area(a, quantise(a, 3)) == disagreement_area(
        permuted, quantise(permuted, 3)
    )


def test_area_agrees_with_counting_points() -> None:
    # A second method: classify random rational points exactly. 4,000 points give a standard
    # error of at most 1/126 for the share; 5 of them is a loose bound that a wrong area fails.
    # Many random networks never change sign in the box; take the first whose rounding matters.
    for seed in range(50):
        rng = random.Random(seed)
        a = generic(rng, (2, 5, 1))
        b = quantise(a, 2)
        share = disagreement_area(a, b) / 4
        if 0 < share < 1:
            break
    n, hits = 4000, 0
    for _ in range(n):
        x = [Q(rng.randint(-(10**6), 10**6), 10**6) for _ in range(2)]
        hits += (a(x)[0] > 0) != (b(x)[0] > 0)
    assert 0 < share < 1
    assert abs(Q(hits, n) - share) < 5 * Q(1, 126)


def test_quantised_rows_are_on_their_grid() -> None:
    a = generic(random.Random(3), (2, 6, 1))
    for bits in (2, 3, 4, 8):
        for row, original in zip(
            quantise(a, bits).layers[0].weight.rows(), a.layers[0].weight.rows(), strict=True
        ):
            scale = max(abs(v) for v in original)
            levels = set(row)
            assert len(levels) <= 2**bits - 1
            assert all(abs(v) <= scale * Q(1001, 1000) for v in row)


def test_side_by_side_refines_both() -> None:
    a = generic(random.Random(5), (2, 3, 3, 1))
    b = quantise(a, 2)
    box = Domain.box(2)

    def count(net: ExactMLP) -> int:
        return len(enumerate_regions(net, box, lower_dimensional=False).full_dimensional)

    both = count(side_by_side(a, b))
    assert both >= max(count(a), count(b))
