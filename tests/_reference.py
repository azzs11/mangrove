"""Pure-Fraction reference implementations and Hypothesis strategies shared by the tests.

The library uses FLINT for speed. These deliberately naive versions use only the standard library,
so agreement between the two is evidence that neither has an arithmetic bug.
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from itertools import pairwise

import torch
from hypothesis import strategies as st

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
