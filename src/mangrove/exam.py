"""Exam questions for neural-network verifiers with exactly known answers (extension E4).

The protocol is docs/study/verifiers.md. A question asks whether some ``x`` in a box has
``f(x) ≥ τ``, the unsafe set its VNN-LIB file states. Its answer follows from the exact maximum
``M`` of ``f`` on the box: the property holds exactly when ``M < τ``, and a point where ``f``
reaches ``M`` is a counterexample whenever ``τ ≤ M``. Questions never sit on that edge:
``τ = M ± δ s`` with ``δ > 0``.

**Why the maximum is exact.** The closures of the full-dimensional activation regions cover the
box (the rest has no interior and lies in their closures), ``f`` is affine on each closure, and
an affine function on a polytope is largest at a vertex. So ``M`` is the largest value of ``f``
at a vertex of a region, all computed in rationals.

**What a verifier reads.** Box bounds are float32 values and thresholds float64 values, written as
decimals that parse back to exactly those numbers; the exact answer is worked out for them. Weights
are float32 already, so the ONNX file holds them exactly.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

from mangrove.exact import QMatrix
from mangrove.network import ExactMLP
from mangrove.polyhedra import closure, vertices
from mangrove.regions import Domain, enumerate_regions
from mangrove.subspace import restrict

__all__ = [
    "Answer",
    "BoxMaximum",
    "Question",
    "box_maximum",
    "float32",
    "float64",
    "grade",
    "onnx_model",
    "question",
    "read_point",
    "vnnlib",
    "wrong_because",
]

type Answer = Literal["holds", "violated", "unknown"]


def float64(x: Fraction) -> Fraction:
    """The float64 nearest to ``x``, as an exact rational."""
    return Fraction(float(x))


def float32(x: Fraction) -> Fraction:
    """The float32 nearest to ``x``, as an exact rational.

    Box bounds are float32 values: the ONNX input is float32, so a verifier that works in its
    precision can state any point of the box exactly, and a counterexample just outside it is
    a mistake about the box, not an artefact of rounding its corners.
    """
    import numpy as np  # noqa: PLC0415 (one conversion; numpy is a core dependency)

    return Fraction(float(np.float32(float(x))))


@dataclass(frozen=True, slots=True)
class BoxMaximum:
    """``value = max f`` over the box ``[lower, upper]``, reached at ``point``."""

    lower: tuple[Fraction, ...]
    upper: tuple[Fraction, ...]
    value: Fraction
    point: tuple[Fraction, ...]
    regions: int


def box_maximum(
    net: ExactMLP,
    lower: Sequence[Fraction],
    upper: Sequence[Fraction],
    *,
    max_regions: int | None = None,
    time_limit: float | None = None,
) -> BoxMaximum:
    """The exact maximum of the single output of ``net`` over ``∏ [lower_i, upper_i]``.

    The box is mapped onto ``[0, 1]^n`` by ``x = lower + diag(upper - lower) t``, which keeps the
    enumerator on its unit cube; points are mapped back exactly.
    """
    n = net.input_dim
    if net.output_dim != 1:
        raise ValueError("the exam asks about networks with one output")
    width = [u - lo for lo, u in zip(lower, upper, strict=True)]
    if any(w <= 0 for w in width):
        raise ValueError("every side of the box needs positive length")
    scale = QMatrix([[width[i] if i == j else Fraction(0) for j in range(n)] for i in range(n)])
    local = restrict(net, list(lower), scale)
    domain = Domain.box(n, Fraction(0), Fraction(1))
    enum = enumerate_regions(
        local, domain, lower_dimensional=False, max_regions=max_regions, time_limit=time_limit
    )
    best: tuple[Fraction, tuple[Fraction, ...]] | None = None
    for region in enum.full_dimensional:
        (row,), (offset,) = region.affine_map
        for t in vertices((*closure(region.constraints), *domain.constraints), n):
            value = sum((a * ti for a, ti in zip(row, t, strict=True)), offset)
            if best is None or value > best[0]:
                best = (value, t)
    if best is None:  # the box has interior, so some region is full-dimensional
        raise AssertionError("no full-dimensional region in a box with interior")
    value, t = best
    point = tuple(lo + w * ti for lo, w, ti in zip(lower, width, t, strict=True))
    return BoxMaximum(tuple(lower), tuple(upper), value, point, len(enum.full_dimensional))


@dataclass(frozen=True, slots=True)
class Question:
    """Does ``f ≤ threshold`` hold on the box? ``truth`` is the exact answer for these floats."""

    lower: tuple[Fraction, ...]
    upper: tuple[Fraction, ...]
    threshold: Fraction
    truth: Literal["holds", "violated"]
    margin: Fraction


def question(maximum: BoxMaximum, delta: Fraction, *, holds: bool) -> Question:
    """``τ = M ± δ · max(1, |M|)`` rounded to float64, with its exact answer.

    Rounding to float64 moves ``τ`` by at most a relative ``2^-53``, far below the smallest margin
    of the protocol, so the side is kept; it is still checked, never assumed.
    """
    s = max(Fraction(1), abs(maximum.value))
    tau = float64(maximum.value + delta * s if holds else maximum.value - delta * s)
    truth: Literal["holds", "violated"] = "holds" if maximum.value < tau else "violated"
    if (truth == "holds") != holds:
        raise ValueError("float64 rounding moved the threshold across the maximum")
    return Question(maximum.lower, maximum.upper, tau, truth, abs(tau - maximum.value) / s)


def _decimal(x: Fraction) -> str:
    """The shortest decimal that parses back to the float64 ``x``."""
    return repr(float(x))


def vnnlib(q: Question) -> str:
    """The question in VNN-LIB: the asserted conditions describe a counterexample."""
    lines = [f"(declare-const X_{i} Real)" for i in range(len(q.lower))]
    lines.append("(declare-const Y_0 Real)")
    for i, (lo, hi) in enumerate(zip(q.lower, q.upper, strict=True)):
        lines.append(f"(assert (>= X_{i} {_decimal(lo)}))")
        lines.append(f"(assert (<= X_{i} {_decimal(hi)}))")
    # VNN-LIB has no strict inequality. Y_0 >= τ also admits f = τ, which is never the exact
    # maximum here (|M - τ| is at least the margin), so the answer is unchanged.
    lines.append(f"(assert (>= Y_0 {_decimal(q.threshold)}))")
    return "\n".join(lines) + "\n"


def read_point(point: Sequence[Fraction]) -> tuple[Fraction, ...]:
    """The network input a claimed point stands for: each coordinate's nearest float32.

    The ONNX input is float32, so this is the point the network receives when the claim is
    replayed. A tool that prints a float32 in decimals usually prints a number that is not itself
    a float32; read literally, a corner of the box then lies outside it by about 1e-17. That
    distance is the printing's, not the tool's.
    """
    return tuple(float32(v) for v in point)


def wrong_because(
    net: ExactMLP, q: Question, answer: Answer, point: Sequence[Fraction] | None = None
) -> str | None:
    """Why an answer is wrong, or None if it is not: the certificate in words."""
    if answer == "unknown":
        return None
    if answer == "holds":
        return None if q.truth == "holds" else "claims holds; the maximiser exceeds the threshold"
    if point is None or len(point) != len(q.lower):
        return "claims violated without a readable point"
    outside = max(
        max(lo - x, x - hi, Fraction(0)) for lo, x, hi in zip(q.lower, point, q.upper, strict=True)
    )
    value = net(point)[0]
    if outside > 0:
        side = "reaches" if value >= q.threshold else "does not reach"
        return f"point outside the box by {float(outside):.3g}; there f {side} the threshold"
    if value < q.threshold:
        return f"point inside the box, but f(x) - threshold = {float(value - q.threshold):.3g}"
    return None


def grade(
    net: ExactMLP, q: Question, answer: Answer, point: Sequence[Fraction] | None = None
) -> Literal["correct", "wrong", "no answer"]:
    """Mark an answer against the exact truth.

    A *violated* answer is correct only with a point inside the box at which ``f ≥ τ`` in exact
    arithmetic (VNN-COMP's zero tolerance, made exact); otherwise it is wrong, whatever the
    truth. The point is taken as given; :func:`read_point` gives the other fair reading of it.
    """
    if answer == "unknown":
        return "no answer"
    if answer == "holds":
        return "correct" if q.truth == "holds" else "wrong"
    if point is None or len(point) != len(q.lower):
        return "wrong"
    inside = all(lo <= x <= hi for lo, x, hi in zip(q.lower, point, q.upper, strict=True))
    # The unsafe set is Y_0 >= tau, as the VNN-LIB file says, so a point on the threshold counts.
    return "correct" if inside and net(point)[0] >= q.threshold else "wrong"


def onnx_model(net: ExactMLP) -> bytes:
    """The network as ONNX (input ``X`` of shape ``[1, n]``, output ``Y`` of shape ``[1, 1]``).

    Gemm with transposed weights, then Relu, per layer; no Relu after the last. Refuses weights
    that float32 cannot hold exactly, since the file must be the network the answers are about.
    """
    import numpy as np  # noqa: PLC0415 (only the exam needs onnx)
    from onnx import TensorProto, checker, helper, numpy_helper  # noqa: PLC0415

    def exact32(m: QMatrix) -> np.ndarray:
        rows = m.rows()
        array = np.array([[float(v) for v in r] for r in rows], dtype=np.float32)
        if any(
            Fraction(float(a)) != v
            for ar, r in zip(array, rows, strict=True)
            for a, v in zip(ar, r, strict=True)
        ):
            raise ValueError("a weight is not a float32 value")
        return array

    nodes, inits = [], []
    current = "X"
    for k, layer in enumerate(net.layers):
        w, b = f"W{k}", f"B{k}"
        inits.append(numpy_helper.from_array(exact32(layer.weight), w))
        inits.append(numpy_helper.from_array(exact32(layer.bias).reshape(-1), b))
        out = "Y" if k == len(net.layers) - 1 else f"Z{k}"
        nodes.append(helper.make_node("Gemm", [current, w, b], [out], transB=1))
        if out != "Y":
            nodes.append(helper.make_node("Relu", [out], [f"H{k}"]))
            current = f"H{k}"
    graph = helper.make_graph(
        nodes,
        "mangrove-exam",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, net.input_dim])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 1])],
        inits,
    )
    # Opset 13 and IR version 8: old enough for the verifiers' ONNX readers; each adapter checks.
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    checker.check_model(model)
    return bytes(model.SerializeToString())
