"""Pure-Fraction reference implementations and Hypothesis strategies shared by the tests.

The library uses FLINT for speed. These deliberately naive versions use only the standard library,
so agreement between the two is evidence that neither has an arithmetic bug.
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from itertools import pairwise, product

import torch
from hypothesis import strategies as st

from mangrove.exact import QMatrix
from mangrove.network import ExactMLP
from mangrove.polyhedra import Constraint, is_nonempty, margin
from mangrove.regions import Domain

type Pattern = tuple[tuple[bool, ...], ...]

type Matrix = list[list[Fraction]]


def matmul(a: Sequence[Sequence[Fraction]], b: Sequence[Sequence[Fraction]]) -> Matrix:
    cols = list(zip(*b, strict=True))
    return [
        [sum((x * y for x, y in zip(row, col, strict=True)), Fraction(0)) for col in cols]
        for row in a
    ]


def mlp_forward(
    weights: Sequence[Sequence[Sequence[Fraction]]],
    biases: Sequence[Sequence[Fraction]],
    x: Sequence[Fraction],
) -> list[Fraction]:
    h = list(x)
    for depth, (w, b) in enumerate(zip(weights, biases, strict=True)):
        z = [
            sum((wij * hj for wij, hj in zip(row, h, strict=True)), Fraction(0)) + bi
            for row, bi in zip(w, b, strict=True)
        ]
        h = z if depth == len(weights) - 1 else [max(v, Fraction(0)) for v in z]
    return h


def rationals(max_denominator: int = 12, bound: int = 5) -> st.SearchStrategy[Fraction]:
    return st.fractions(
        min_value=Fraction(-bound), max_value=Fraction(bound), max_denominator=max_denominator
    )


def rational_matrices(
    n_rows: int, n_cols: int, elements: st.SearchStrategy[Fraction] | None = None
) -> st.SearchStrategy[list[list[Fraction]]]:
    el = elements if elements is not None else rationals()
    return st.lists(
        st.lists(el, min_size=n_cols, max_size=n_cols), min_size=n_rows, max_size=n_rows
    )


def seeded_torch_mlp(widths: Sequence[int], seed: int) -> torch.nn.Sequential:
    """A randomly initialised float32 MLP with PyTorch's default initialisation."""
    torch.manual_seed(seed)
    mods: list[torch.nn.Module] = []
    for i, (a, b) in enumerate(pairwise(widths)):
        mods.append(torch.nn.Linear(a, b))
        if i < len(widths) - 2:
            mods.append(torch.nn.ReLU())
    return torch.nn.Sequential(*mods)


# -- independent region references (decision 005) ----------------------------------------------


def regions_1d(net: ExactMLP, lo: Fraction, hi: Fraction) -> dict[str, int]:
    """Exact region counts of a 1-input network on ``[lo, hi]`` without any LP.

    On an interval where the patterns of earlier layers are fixed, each pre-activation of the next
    layer is affine, so its zero is found from two evaluations. Refining layer by layer gives every
    breakpoint. Patterns are then read off at breakpoints and interval midpoints. An activation
    region is convex, hence one pattern is one region.
    """
    points = {lo, hi}
    for depth, width in enumerate(net.hidden_widths):
        pts = sorted(points)
        new: set[Fraction] = set()
        for p, q in pairwise(pts):
            x1, x2 = p + (q - p) / 3, p + 2 * (q - p) / 3
            z1, z2 = net.preactivations([x1])[depth], net.preactivations([x2])[depth]
            for j in range(width):
                slope = (z2[j] - z1[j]) / (x2 - x1)
                if slope != 0:
                    root = x1 - z1[j] / slope
                    if p < root < q:
                        new.add(root)
        points |= new
    pts = sorted(points)
    mids = [(p + q) / 2 for p, q in pairwise(pts)]
    all_patterns = {net.activation_pattern([x]) for x in [*pts, *mids]}
    full_patterns = {net.activation_pattern([x]) for x in mids}

    def affine(p: Fraction, q: Fraction) -> tuple[tuple[Fraction, ...], tuple[Fraction, ...]]:
        x1, x2 = p + (q - p) / 3, p + 2 * (q - p) / 3
        y1, y2 = net([x1]), net([x2])
        slopes = tuple((b - a) / (x2 - x1) for a, b in zip(y1, y2, strict=True))
        return slopes, tuple(a - s * x1 for a, s in zip(y1, slopes, strict=True))

    maps = [affine(p, q) for p, q in pairwise(pts)]
    runs = 1 + sum(1 for m1, m2 in pairwise(maps) if m1 != m2)
    return {
        "r1": len(all_patterns),
        "r2": len(full_patterns),
        "r4": runs,
        "r5": runs,  # in 1D, closures of intervals meet only at points, which are facets
        "r6": len(set(maps)),
    }


def brute_force_patterns(net: ExactMLP, domain: Domain) -> tuple[set[Pattern], set[Pattern]]:
    """(all non-empty patterns, full-dimensional patterns) by trying every pattern.

    Shares only the LP helpers with the oracle, not its splitting logic.
    """
    n_vars = domain.n_vars
    widths = net.hidden_widths
    all_bits = list(product([True, False], repeat=sum(widths)))
    found: set[Pattern] = set()
    full: set[Pattern] = set()
    for bits in all_bits:
        pattern: list[tuple[bool, ...]] = []
        k = 0
        for w in widths:
            pattern.append(tuple(bits[k : k + w]))
            k += w
        cons: list[Constraint] = []
        lin = QMatrix(
            [[Fraction(int(i == j)) for j in range(net.input_dim)] for i in range(net.input_dim)]
        )
        off = QMatrix.zeros(net.input_dim, 1)
        for layer, layer_bits in zip(net.layers[:-1], pattern, strict=True):
            z_lin, z_off = layer.weight @ lin, layer.weight @ off + layer.bias
            rows, cs = z_lin.rows(), z_off.column_values()
            for j, active in enumerate(layer_bits):
                a = (*rows[j], *([Fraction(0)] * (n_vars - net.input_dim)))
                if active:
                    cons.append(Constraint(a, cs[j], strict=True))
                else:
                    cons.append(Constraint(tuple(-v for v in a), -cs[j], strict=False))
            mask = QMatrix(
                [
                    [Fraction(int(i == k2 and layer_bits[i])) for k2 in range(len(layer_bits))]
                    for i in range(len(layer_bits))
                ]
            )
            lin, off = mask @ z_lin, mask @ z_off
        all_cons = (*domain.constraints, *cons)
        ok, _ = is_nonempty(all_cons, n_vars)
        if ok:
            found.add(tuple(pattern))
            res = margin(all_cons, n_vars, all_strict=True)
            if res.margin is not None and res.margin > 0:
                full.add(tuple(pattern))
    return found, full
