"""Events against hand-worked motions and against the region enumerator, which shares no code."""

from __future__ import annotations

import random
from fractions import Fraction as Q
from itertools import pairwise

import pytest

from mangrove.exact import QMatrix
from mangrove.kinetics import DegenerateMotionError, Film, region_events
from mangrove.network import ExactMLP, Layer, Pattern
from mangrove.regions import Domain, enumerate_regions


def shallow(*lines: tuple[Q | int, Q | int, Q | int]) -> ExactMLP:
    hidden = Layer(QMatrix([x[:2] for x in lines]), QMatrix.column([x[2] for x in lines]))
    return ExactMLP((hidden, Layer(QMatrix([[1] * len(lines)]), QMatrix.column([0]))))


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


def blend(a: ExactMLP, b: ExactMLP, t: Q) -> ExactMLP:
    return ExactMLP(
        tuple(
            Layer(x.weight.scale(1 - t) + y.weight.scale(t), x.bias.scale(1 - t) + y.bias.scale(t))
            for x, y in zip(a.layers, b.layers, strict=True)
        )
    )


def oracle(net: ExactMLP) -> frozenset[Pattern]:
    box = Domain.box(2, Q(-1), Q(1))
    return frozenset(
        r.pattern for r in enumerate_regions(net, box, lower_dimensional=False).full_dimensional
    )


def test_a_line_leaves_through_a_corner() -> None:
    # x + y = c with c from 1 to 3 leaves the square at c = 2, halfway.
    film = region_events(shallow((1, 1, -1)), shallow((1, 1, -3)))
    (event,) = film.events
    assert event.after <= Q(1, 2) <= event.before
    assert event.before - event.after <= Q(1, 2**24)
    assert event.died == {((True,),)}
    assert film.counts == (2, 1)


def test_a_triangle_turns_over_and_the_count_does_not_notice() -> None:
    # x = 0, y = 0 and x + y = c with c from -1/2 to 1/2: one triangle shrinks
    # to a point and another grows on the other side.
    lines = (1, 0, 0), (0, 1, 0)
    film = region_events(shallow(*lines, (1, 1, Q(1, 2))), shallow(*lines, (1, 1, Q(-1, 2))))
    (event,) = film.events
    assert event.after <= Q(1, 2) <= event.before
    assert event.died == {((False, False, True),)}
    assert event.born == {((True, True, False),)}
    assert film.counts == (7, 7)


def test_an_irrational_moment() -> None:
    # The second neuron is (1 + t)(x + 2 + t) - 5. Its line x = 5 / (1 + t) - 2 - t enters the
    # square when (t + 2)^2 = 6, at both right corners at once.
    def net(t: int) -> ExactMLP:
        return ExactMLP(
            (
                Layer(QMatrix([[1, 0]]), QMatrix.column([2 + t])),
                Layer(QMatrix([[1 + t]]), QMatrix.column([-5])),
                Layer(QMatrix([[1]]), QMatrix.column([0])),
            )
        )

    (event,) = region_events(net(0), net(1)).events
    assert (event.after + 2) ** 2 < 6 < (event.before + 2) ** 2
    assert event.before - event.after <= Q(1, 2**24)
    assert event.born == {((True,), (True,))}


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("widths", [(2, 5, 1), (2, 3, 3, 1), (2, 3, 2, 2, 1)])
def test_against_the_enumerator(widths: tuple[int, ...], seed: int) -> None:
    rng = random.Random(f"{widths}-{seed}")
    a, b = generic(rng, widths), generic(rng, widths)
    film = region_events(a, b)
    now = film.start
    assert now == oracle(a)
    marks = [Q(0), *(t for e in film.events for t in (e.after, e.before)), Q(1)]
    assert marks == sorted(marks)
    for k in range(len(film.events) + 1):
        lo, hi = marks[2 * k], marks[2 * k + 1]
        for _ in range(2):
            t = lo + (hi - lo) * Q(rng.randint(1, 999), 1000)
            assert oracle(blend(a, b, t)) == now
        if k < len(film.events):
            e = film.events[k]
            assert e.died <= now
            assert not e.born & now
            now = (now - e.died) | e.born
    assert now == film.end == oracle(b)


def test_backwards_is_the_same_film() -> None:
    rng = random.Random(5)
    a, b = generic(rng, (2, 4, 3, 1)), generic(rng, (2, 4, 3, 1))
    there, back = region_events(a, b), region_events(b, a)
    assert there.events
    assert [(e.born, e.died) for e in there.events] == [
        (e.died, e.born) for e in reversed(back.events)
    ]


def test_reordering_and_rescaling_neurons_changes_nothing() -> None:
    # Reverse the first layer's neurons, tripling each and dividing what reads it by three.
    rng = random.Random(11)
    a, b = generic(rng, (2, 3, 3, 1)), generic(rng, (2, 3, 3, 1))

    def disguise(net: ExactMLP) -> ExactMLP:
        first, second, *rest = net.layers
        return ExactMLP(
            (
                Layer(
                    QMatrix(first.weight.rows()[::-1]).scale(3),
                    QMatrix.column(first.bias.column_values()[::-1]).scale(3),
                ),
                Layer(QMatrix([r[::-1] for r in second.weight.rows()]).scale(Q(1, 3)), second.bias),
                *rest,
            )
        )

    def relabel(patterns: frozenset[Pattern]) -> frozenset[Pattern]:
        return frozenset((p[0][::-1], *p[1:]) for p in patterns)

    plain, hidden = region_events(a, b), region_events(disguise(a), disguise(b))
    assert plain.events
    assert [(e.born, e.died) for e in plain.events] == [
        (relabel(e.born), relabel(e.died)) for e in hidden.events
    ]


def test_a_degenerate_start_is_refused() -> None:
    with pytest.raises(DegenerateMotionError):
        region_events(shallow((1, 1, 0)), shallow((1, 1, 1)))  # the line starts on two corners


def test_nothing_moves() -> None:
    net = shallow((1, Q(1, 3), Q(1, 7)))
    assert region_events(net, net) == Film(oracle(net), oracle(net), ())
