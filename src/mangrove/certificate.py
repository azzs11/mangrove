"""Certificates for region counts, checked by ``checker/check_count.py``.

A certificate is the splitting tree of :mod:`mangrove.regions` in preorder. A neuron that cuts the
current cell gives ``"split"``, the active side first. Otherwise the node names the side the cell
lies on, with multipliers ``λ ≥ 0`` such that ``±z + Σ λ_i g_i`` is a constant ``≤ 0``: a proof
that the other side has no interior. They are the dual solution of the LP that maximises ``±z``
over the cell. A leaf holds an interior point.

The inequalities ``g_i ≥ 0`` of a cell are numbered: for each input ``x_k − lower_k`` then
``upper_k − x_k`` (``x_k + h`` and ``h − x_k`` on the cube ``[-h, h]^n``), and after them one per
neuron in order, ``z`` if active and ``−z`` if not.

A maximum certificate (``certify_maximum``) has the same tree; each leaf also carries multipliers
that bound the output on it, and the certificate names a point where the bound is reached.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import cdd
import cdd.gmp

from mangrove.network import ExactMLP
from mangrove.polyhedra import Constraint, margin

__all__ = ["certify_count", "certify_maximum"]

_ZERO = Fraction(0)
_ONE = Fraction(1)

type _Row = tuple[tuple[Fraction, ...], Fraction]


def _q(v: Fraction) -> str:
    return f"{v.numerator}/{v.denominator}"


def _value(row: _Row, x: Sequence[Fraction]) -> Fraction:
    return sum((a * v for a, v in zip(row[0], x, strict=True)), row[1])


def _negated(row: _Row) -> _Row:
    return tuple(-a for a in row[0]), -row[1]


@dataclass(frozen=True, slots=True)
class _Cell:
    rows: tuple[_Row, ...]
    witness: tuple[Fraction, ...]  # strictly inside every row that is not constant

    def maximum(self, row: _Row) -> tuple[Fraction, list[list[int | str]]]:
        """The maximum of ``row`` over the closed cell, and multipliers that prove it."""
        table = [[c, *a] for a, c in self.rows] + [[row[1], *row[0]]]
        lp = cdd.gmp.linprog_from_array(table, obj_type=cdd.LPObjType.MAX)
        cdd.gmp.linprog_solve(lp)
        if lp.status != cdd.LPStatusType.OPTIMAL:  # the cell is bounded and not empty
            raise RuntimeError(f"unexpected LP status {lp.status!r}")
        proof: list[list[int | str]] = [[i, _q(Fraction(v))] for i, v in lp.dual_solution if v]
        return Fraction(lp.obj_value), proof

    def side(self, row: _Row) -> _Cell:
        """The part where ``row`` is positive, which must have an interior."""
        rows = (*self.rows, row)
        if _value(row, self.witness) > 0:
            return _Cell(rows, self.witness)
        found = margin([Constraint(a, c, strict=True) for a, c in rows if any(a)], len(row[0]))
        if found.witness is None or found.margin is None or found.margin <= 0:
            raise RuntimeError("a side reached by a positive maximum has no interior")
        return _Cell(rows, found.witness)


def _tree(
    net: ExactMLP,
    box: tuple[_Row, ...],
    centre: tuple[Fraction, ...],
    leaf: Callable[[_Cell, list[_Row]], list[Any]],
) -> tuple[list[Any], int]:
    """The splitting tree over ``box`` in preorder, and its number of leaves.

    ``leaf(cell, hidden)`` gives a leaf's node; ``hidden`` are the last hidden layer's outputs
    on the cell, as affine rows.
    """
    n = net.input_dim
    unit = [tuple(_ONE if i == k else _ZERO for i in range(n)) for k in range(n)]
    layers = [(la.weight.rows(), la.bias.column_values()) for la in net.layers[:-1]]
    nodes: list[Any] = []
    leaves = 0

    def affine(k: int, inputs: Sequence[_Row]) -> list[_Row]:
        weight, bias = layers[k]
        return [
            (
                tuple(
                    sum((w * h[0][i] for w, h in zip(row, inputs, strict=True)), _ZERO)
                    for i in range(n)
                ),
                sum((w * h[1] for w, h in zip(row, inputs, strict=True)), b),
            )
            for row, b in zip(weight, bias, strict=True)
        ]

    def visit(cell: _Cell, k: int, z: list[_Row], bits: tuple[bool, ...]) -> None:
        nonlocal leaves
        if len(bits) == len(z):  # the layer is settled: its outputs are the next layer's inputs
            off: _Row = ((_ZERO,) * n, _ZERO)
            outputs = [row if on else off for row, on in zip(z, bits, strict=True)]
            if k + 1 == len(layers):
                leaves += 1
                nodes.append(leaf(cell, outputs))
                return
            visit(cell, k + 1, affine(k + 1, outputs), ())
            return
        row = z[len(bits)]
        for on, opposite in ((False, row), (True, _negated(row))):
            if _value(opposite, cell.witness) > 0 or (on and row[1] <= 0 and not any(row[0])):
                continue  # this side is not empty; a pre-activation that is 0 counts as off
            top, proof = cell.maximum(opposite)
            if top <= 0:
                nodes.append(["on" if on else "off", proof])
                kept = _Cell((*cell.rows, _negated(opposite)), cell.witness)
                visit(kept, k, z, (*bits, on))
                return
        nodes.append(["split"])
        visit(cell.side(row), k, z, (*bits, True))
        visit(cell.side(_negated(row)), k, z, (*bits, False))

    if not layers:
        raise ValueError("a network without hidden layers has no regions to walk")
    start: list[_Row] = [(e, _ZERO) for e in unit]
    visit(_Cell(box, centre), 0, affine(0, start), ())
    return nodes, leaves


def _box_rows(lower: Sequence[Fraction], upper: Sequence[Fraction]) -> tuple[_Row, ...]:
    """``x_k − lower_k ≥ 0`` then ``upper_k − x_k ≥ 0`` for each input, in that order."""
    n = len(lower)
    unit = [tuple(_ONE if i == k else _ZERO for i in range(n)) for k in range(n)]
    return tuple(
        r
        for e, lo, hi in zip(unit, lower, upper, strict=True)
        for r in ((e, -lo), (tuple(-v for v in e), hi))
    )


def certify_count(net: ExactMLP, half_width: Fraction = _ONE) -> dict[str, Any]:
    """A JSON-ready certificate of the number of activation regions (R2) on ``[-h, h]^n``."""
    n = net.input_dim
    box = _box_rows([-half_width] * n, [half_width] * n)
    nodes, leaves = _tree(
        net, box, (_ZERO,) * n, lambda cell, _: ["leaf", [_q(v) for v in cell.witness]]
    )
    return {
        "format": "mangrove.count-certificate",
        "version": 1,
        "half_width": _q(half_width),
        "regions": leaves,
        "nodes": nodes,
    }


def certify_maximum(
    net: ExactMLP, lower: Sequence[Fraction], upper: Sequence[Fraction]
) -> dict[str, Any]:
    """A JSON-ready certificate that ``max f = M`` on the box ``∏ [lower_k, upper_k]``.

    The splitting tree covers the box: a split keeps both closed halves, and a side left out
    has no interior, so the closed leaves cover the box. At each leaf the output is an affine
    ``f``, and multipliers ``λ ≥ 0`` make ``(f − M) + Σ λ_i g_i`` a constant ``≤ 0``, so ``f ≤ M``
    there. A point of the box with ``f = M`` shows that the bound is reached.
    """
    if net.output_dim != 1:
        raise ValueError("the maximum is certified for networks with one output")
    n = net.input_dim
    box = _box_rows(lower, upper)
    centre = tuple((lo + hi) / 2 for lo, hi in zip(lower, upper, strict=True))
    out_w = net.layers[-1].weight.rows()[0]
    out_b = net.layers[-1].bias.column_values()[0]
    found: list[tuple[_Cell, _Row]] = []

    def output(hidden: list[_Row]) -> _Row:
        return (
            tuple(
                sum((w * h[0][i] for w, h in zip(out_w, hidden, strict=True)), _ZERO)
                for i in range(n)
            ),
            sum((w * h[1] for w, h in zip(out_w, hidden, strict=True)), out_b),
        )

    def leaf(cell: _Cell, hidden: list[_Row]) -> list[Any]:
        f = output(hidden)
        found.append((cell, f))
        return ["leaf", [_q(v) for v in cell.witness], len(found) - 1]

    nodes, leaves = _tree(net, box, centre, leaf)
    best = max(cell.maximum(f)[0] for cell, f in found)
    proofs = []
    for cell, f in found:
        top, proof = cell.maximum((f[0], f[1] - best))
        assert top <= 0  # best is the largest leaf maximum
        proofs.append(proof)
    for node in nodes:  # replace each leaf's index by its bound proof
        if node[0] == "leaf":
            node[2] = proofs[node[2]]
    point = _attaining(net, lower, upper, best)
    return {
        "format": "mangrove.maximum-certificate",
        "version": 1,
        "lower": [_q(v) for v in lower],
        "upper": [_q(v) for v in upper],
        "maximum": _q(best),
        "point": [_q(v) for v in point],
        "regions": leaves,
        "nodes": nodes,
    }


def _attaining(
    net: ExactMLP, lower: Sequence[Fraction], upper: Sequence[Fraction], value: Fraction
) -> tuple[Fraction, ...]:
    """A point of the box where the output equals ``value`` (found by exact enumeration)."""
    from mangrove.exam import box_maximum  # noqa: PLC0415 (exam imports nothing from here)

    found = box_maximum(net, lower, upper)
    if found.value != value:
        raise AssertionError("the tree and the enumerator disagree on the maximum")
    return found.point
