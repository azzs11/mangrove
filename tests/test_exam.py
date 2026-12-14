from __future__ import annotations

import dataclasses
import random
from fractions import Fraction as Q
from itertools import pairwise

import numpy as np
import pytest

from mangrove.exact import QMatrix
from mangrove.exam import (
    box_maximum,
    grade,
    onnx_model,
    question,
    read_point,
    vnnlib,
    wrong_because,
)
from mangrove.network import ExactMLP, Layer


def generic(rng: random.Random, widths: tuple[int, ...]) -> ExactMLP:
    def q() -> Q:  # dyadic, so every weight is a float32 value
        return Q(rng.randint(-1024, 1024), 1024)

    return ExactMLP(
        tuple(
            Layer(
                QMatrix([[q() for _ in range(n)] for _ in range(m)]),
                QMatrix.column([q() for _ in range(m)]),
            )
            for n, m in pairwise(widths)
        )
    )


def test_a_hand_worked_maximum() -> None:
    # f = relu(x1 - 1/4) - relu(x2) on [0, 1]^2 is largest at (1, 0), where it is 3/4.
    net = ExactMLP(
        (
            Layer(QMatrix([[Q(1), Q(0)], [Q(0), Q(1)]]), QMatrix.column([Q(-1, 4), Q(0)])),
            Layer(QMatrix([[Q(1), Q(-1)]]), QMatrix.column([Q(0)])),
        )
    )
    m = box_maximum(net, [Q(0), Q(0)], [Q(1), Q(1)])
    assert m.value == Q(3, 4)
    assert m.point == (Q(1), Q(0))


@pytest.mark.parametrize("widths", [(2, 5, 1), (3, 4, 4, 1), (4, 6, 1)])
def test_no_sample_beats_the_maximum(widths: tuple[int, ...]) -> None:
    rng = random.Random(str(widths))
    net = generic(rng, widths)
    lower = [Q(rng.randint(-50, 0), 100) for _ in range(widths[0])]
    upper = [lo + Q(rng.randint(1, 40), 100) for lo in lower]
    m = box_maximum(net, lower, upper)
    assert net(m.point)[0] == m.value
    for _ in range(500):
        t = [Q(rng.randint(0, 1000), 1000) for _ in lower]
        x = [lo + (hi - lo) * ti for lo, hi, ti in zip(lower, upper, t, strict=True)]
        assert net(x)[0] <= m.value


def test_questions_on_both_sides_and_their_grading() -> None:
    rng = random.Random(1)
    net = generic(rng, (2, 6, 1))
    m = box_maximum(net, [Q(-1, 2), Q(-1, 2)], [Q(1, 2), Q(1, 2)])
    for k in (4, 20, 40):
        holds = question(m, Q(1, 2**k), holds=True)
        violated = question(m, Q(1, 2**k), holds=False)
        assert holds.threshold > m.value > violated.threshold
        assert grade(net, holds, "holds") == "correct"
        assert grade(net, violated, "holds") == "wrong"
        assert grade(net, violated, "violated", m.point) == "correct"
        assert grade(net, holds, "violated", m.point) == "wrong"
        outside = (m.upper[0] + 1, m.point[1])
        assert grade(net, violated, "violated", outside) == "wrong"
        assert grade(net, violated, "unknown") == "no answer"


def test_vnnlib_numbers_parse_back_exactly() -> None:
    net = generic(random.Random(2), (2, 4, 1))
    m = box_maximum(net, [Q(1, 3), Q(-2, 7)], [Q(1, 2), Q(1, 9)])
    q = question(m, Q(1, 2**30), holds=False)
    numbers = [line.split()[-1].rstrip(")") for line in vnnlib(q).splitlines() if "assert" in line]
    assert Q(float(numbers[-1])) == q.threshold
    assert [Q(float(v)) for v in numbers[:-1:2]] == [Q(float(lo)) for lo in q.lower]


def test_onnx_file_computes_the_network() -> None:
    ort = pytest.importorskip("onnxruntime")
    net = generic(random.Random(3), (3, 5, 4, 1))
    session = ort.InferenceSession(onnx_model(net))
    rng = random.Random(4)
    for _ in range(20):
        x = [Q(rng.randint(-64, 64), 64) for _ in range(3)]
        (y,) = session.run(None, {"X": np.array([[float(v) for v in x]], dtype=np.float32)})
        assert abs(float(y[0, 0]) - float(net(x)[0])) < 1e-4


def test_onnx_refuses_weights_float32_cannot_hold() -> None:
    net = generic(random.Random(5), (2, 3, 1))
    first = net.layers[0]
    rows = [list(r) for r in first.weight.rows()]
    rows[0][0] = Q(1, 3)
    bad = ExactMLP((Layer(QMatrix(rows), first.bias), *net.layers[1:]))
    with pytest.raises(ValueError, match="float32"):
        onnx_model(bad)


def test_wrong_answers_say_why() -> None:
    net = generic(random.Random(1), (2, 6, 1))
    m = box_maximum(net, [Q(-1, 2), Q(-1, 2)], [Q(1, 2), Q(1, 2)])
    holds = question(m, Q(1, 16), holds=True)
    violated = question(m, Q(1, 16), holds=False)
    assert wrong_because(net, violated, "violated", m.point) is None
    assert wrong_because(net, holds, "holds") is None
    assert "maximiser" in (wrong_because(net, violated, "holds") or "")
    assert "inside the box" in (wrong_because(net, holds, "violated", m.point) or "")
    nudged = (m.upper[0] + Q(1, 10**9), m.point[1])
    assert "outside the box" in (wrong_because(net, violated, "violated", nudged) or "")


def test_a_point_on_the_threshold_is_a_counterexample() -> None:
    net = generic(random.Random(1), (2, 6, 1))
    m = box_maximum(net, [Q(-1, 2), Q(-1, 2)], [Q(1, 2), Q(1, 2)])
    on_it = dataclasses.replace(question(m, Q(1, 16), holds=False), threshold=m.value)
    assert grade(net, on_it, "violated", m.point) == "correct"
    assert wrong_because(net, on_it, "violated", m.point) is None


def test_a_printed_float32_is_read_as_that_float32() -> None:
    # 0.1f is 13421773 / 2^27. The usual 16-digit decimal of it is a different number, which at a
    # corner of the box would lie outside by 1e-17 or so.
    corner = Q(13421773, 2**27)
    printed = Q("0.1000000014901161")
    assert printed != corner
    assert read_point([printed, corner]) == (corner, corner)
    # A point off by a whole float32 step is still off.
    step = Q(1, 2**27)
    assert read_point([corner + step]) == (corner + step,)
