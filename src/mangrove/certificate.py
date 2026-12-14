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

__all__ = ["certify_count", "certify_maximum", "certify_maximum_grid"]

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


type Objective = Sequence[tuple[Sequence[Fraction], Fraction]]


def certify_maximum(
    net: ExactMLP,
    lower: Sequence[Fraction],
    upper: Sequence[Fraction],
    objective: Objective | None = None,
) -> dict[str, Any]:
    """A JSON-ready certificate that ``max_x min_j h_j(f(x)) = M`` on ``∏ [lower_k, upper_k]``.

    Each ``h_j(y) = ⟨c_j, y⟩ + d_j`` is given as ``(c_j, d_j)``; the default is ``y_0`` alone,
    the largest value of a single output. A VNN-LIB property whose unsafe set is a conjunction
    ``h_j(y) ≥ 0`` is violated on the box exactly when ``M ≥ 0``.

    The splitting tree covers the box: a split keeps both closed halves, and a side left out has
    no interior, so the closed leaves cover the box. On a leaf every ``h_j ∘ f`` is affine. The
    leaf carries weights ``μ_j ≥ 0`` summing to 1 and multipliers ``λ_i ≥ 0`` such that
    ``Σ μ_j h_j − M + Σ λ_i g_i`` is a constant ``≤ 0``; then ``min_j h_j ≤ Σ μ_j h_j ≤ M`` there.
    Both come from the dual of the LP ``max t`` subject to ``t ≤ h_j(x)`` on the cell. A point of
    the box where the minimum equals ``M`` shows that the bound is reached.
    """
    n = net.input_dim
    out_rows = net.layers[-1].weight.rows()
    out_bias = net.layers[-1].bias.column_values()
    if objective is None:
        objective = [(tuple(_ONE if k == 0 else _ZERO for k in range(len(out_rows))), _ZERO)]
    if not objective or any(len(c) != len(out_rows) for c, _ in objective):
        raise ValueError("each objective row needs one coefficient per output")
    found: list[tuple[_Cell, list[_Row]]] = []

    def affine(weights: Sequence[Fraction], rows: Sequence[_Row], constant: Fraction) -> _Row:
        return (
            tuple(
                sum((w * r[0][i] for w, r in zip(weights, rows, strict=True)), _ZERO)
                for i in range(n)
            ),
            sum((w * r[1] for w, r in zip(weights, rows, strict=True)), constant),
        )

    def leaf(cell: _Cell, hidden: list[_Row]) -> list[Any]:
        outputs = [affine(w, hidden, b) for w, b in zip(out_rows, out_bias, strict=True)]
        found.append((cell, [affine(c, outputs, d) for c, d in objective]))
        return ["leaf", [_q(v) for v in cell.witness], len(found) - 1]

    nodes, leaves = _tree(net, _box_rows(lower, upper), _centre(lower, upper), leaf)
    solved = [_minimax(cell, h) for cell, h in found]
    best_index = max(range(len(solved)), key=lambda k: solved[k][0])
    best, point = solved[best_index][0], solved[best_index][1]
    # A leaf's dual already proves ``Σ μ_j h_j + Σ λ_i g_i = v ≤ M``, with ``v`` its own maximum;
    # subtracting ``M`` changes only the constant, so the same multipliers serve against ``M``.
    for node in nodes:  # replace each leaf's index by its bound proof
        if node[0] == "leaf":
            _, _, proof, weights = solved[node[2]]
            node[2:] = [proof, weights]
    return {
        "format": "mangrove.maximum-certificate",
        "version": 1,
        "lower": [_q(v) for v in lower],
        "upper": [_q(v) for v in upper],
        "objective": [[*(_q(v) for v in c), _q(d)] for c, d in objective],
        "maximum": _q(best),
        "point": [_q(v) for v in point],
        "regions": leaves,
        "nodes": nodes,
    }


def _centre(lower: Sequence[Fraction], upper: Sequence[Fraction]) -> tuple[Fraction, ...]:
    return tuple((lo + hi) / 2 for lo, hi in zip(lower, upper, strict=True))


def _minimax(
    cell: _Cell, h: Sequence[_Row]
) -> tuple[Fraction, tuple[Fraction, ...], list[list[int | str]], list[str]]:
    """``max_x min_j h_j(x)`` over the closed cell, a maximiser, and the dual that proves it.

    The LP is in ``(x, t)``: maximise ``t`` subject to ``g_i(x) ≥ 0`` and ``h_j(x) − t ≥ 0``. Its
    dual gives ``λ`` on the cell's rows and ``μ`` on the ``h`` rows; the coefficient of ``t``
    forces ``Σ μ_j = 1``.
    """
    m = len(cell.rows)
    table = [[c, *a, _ZERO] for a, c in cell.rows]
    table += [[c, *a, -_ONE] for a, c in h]
    table.append([_ZERO, *(_ZERO for _ in h[0][0]), _ONE])
    lp = cdd.gmp.linprog_from_array(table, obj_type=cdd.LPObjType.MAX)
    cdd.gmp.linprog_solve(lp)
    if lp.status != cdd.LPStatusType.OPTIMAL:  # the cell is bounded and not empty
        raise RuntimeError(f"unexpected LP status {lp.status!r}")
    dual = {i: Fraction(v) for i, v in lp.dual_solution if v}
    proof: list[list[int | str]] = [[i, _q(v)] for i, v in dual.items() if i < m]
    weights = [_q(dual.get(m + j, _ZERO)) for j in range(len(h))]
    point = tuple(Fraction(v) for v in lp.primal_solution[:-1])
    return Fraction(lp.obj_value), point, proof, weights


def certify_maximum_grid(  # noqa: PLR0913 (the box, its grid, the question, the workers)
    net: ExactMLP,
    lower: Sequence[Fraction],
    upper: Sequence[Fraction],
    pieces: Sequence[int],
    *,
    objective: Objective | None = None,
    workers: int = 1,
) -> dict[str, Any]:
    """The certificate of :func:`certify_maximum`, built on a grid of sub-boxes.

    Axis ``k`` is cut into ``pieces[k]`` equal parts. Each sub-box gets its own certificate, so
    the work splits across ``workers`` processes and no single tree has to hold every region of
    the box. The grid's maximum is the largest of the parts' maxima, because the closed sub-boxes
    cover the box; a region that crosses a cut is simply counted in each part it meets.
    """
    import itertools  # noqa: PLC0415
    from concurrent.futures import ProcessPoolExecutor  # noqa: PLC0415

    if len(pieces) != len(lower) or any(p < 1 for p in pieces):
        raise ValueError("one positive number of pieces per axis")
    cuts = [
        [lo + (hi - lo) * Fraction(i, p) for i in range(p + 1)]
        for lo, hi, p in zip(lower, upper, pieces, strict=True)
    ]
    cells = [
        (
            [c[i] for c, i in zip(cuts, index, strict=True)],
            [c[i + 1] for c, i in zip(cuts, index, strict=True)],
        )
        for index in itertools.product(*(range(p) for p in pieces))
    ]
    from mangrove.io import Provenance, dumps  # noqa: PLC0415 (io does not import this module)

    text = dumps(net, Provenance(source="certify_maximum_grid"))  # flint matrices do not pickle
    jobs = [(text, lo, hi, objective) for lo, hi in cells]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            parts = list(pool.map(_part, jobs))
    else:
        parts = [_part(job) for job in jobs]
    best = max(parts, key=lambda part: Fraction(part["maximum"]))
    return {
        "format": "mangrove.maximum-grid-certificate",
        "version": 1,
        "lower": [_q(v) for v in lower],
        "upper": [_q(v) for v in upper],
        "objective": best["objective"],
        "cuts": [[_q(v) for v in c] for c in cuts],
        "maximum": best["maximum"],
        "parts": parts,
    }


def _part(job: tuple[str, list[Fraction], list[Fraction], Objective | None]) -> dict[str, Any]:
    from mangrove.io import loads  # noqa: PLC0415

    text, lo, hi, objective = job
    return certify_maximum(loads(text)[0], lo, hi, objective)
