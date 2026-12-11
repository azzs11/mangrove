"""Tropical (max-plus) representation of a ReLU network.

A tropical Puiseux polynomial in ``n`` variables is

    F(x) = max_k ( c_k + ⟨a_k, x⟩ ),    a_k ∈ Q^n,  c_k ∈ Q,

stored as a map from exponent ``a_k`` to coefficient ``c_k``. With rational weights the exponents
are rational, hence "Puiseux" (Lezeau et al. 2024). Zhang, Naitzat and Lim (2018, Thm 5.4) show
that every ReLU network is a difference of two such polynomials, ``N = F − G``. The construction
below proves it layer by layer, which is also how it is computed.

Write every input coordinate as ``F_i − G_i`` (initially ``F_i = x_i``, ``G_i = 0``). Split the
weights into positive and negative parts, ``W = W⁺ − W⁻``, both entrywise nonnegative. Then

    z_j = Σ_i W_ji (F_i − G_i) + b_j = H_j − K_j, with
    H_j = Σ_i W⁺_ji F_i + Σ_i W⁻_ji G_i + b_j,    K_j = Σ_i W⁻_ji F_i + Σ_i W⁺_ji G_i,

and ``max(z_j, 0) = max(H_j, K_j) − K_j``. Ordinary sums of tropical polynomials are tropical
products, nonnegative scalings are tropical powers, and ``max`` is the tropical sum, so ``H_j``,
``K_j`` and ``max(H_j, K_j)`` are tropical polynomials again. This needs nonnegative scalars only,
which is why the weights are split.

The number of monomials can grow exponentially with width and depth, so the construction takes a
term budget and raises when it is exceeded instead of exhausting memory.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction

import cdd
import cdd.gmp

from mangrove.exact import Scalar
from mangrove.network import ExactMLP

__all__ = ["TermBudgetError", "TropicalPolynomial", "newton_polytope_vertices", "tropicalize"]

type Exponent = tuple[Fraction, ...]

_ZERO = Fraction(0)


class TermBudgetError(RuntimeError):
    """The tropical representation would exceed the allowed number of monomials."""


@dataclass(frozen=True, slots=True)
class TropicalPolynomial:
    """``max_k (c_k + ⟨a_k, x⟩)`` with exact rational exponents and coefficients."""

    n_vars: int
    terms: Mapping[Exponent, Fraction]

    def __post_init__(self) -> None:
        if not self.terms:
            raise ValueError("the tropical zero (empty max) is not used here")
        if any(len(a) != self.n_vars for a in self.terms):
            raise ValueError("exponent of the wrong length")

    # -- constructors -------------------------------------------------------------------------

    @classmethod
    def constant(cls, n_vars: int, c: Scalar = 0) -> TropicalPolynomial:
        return cls(n_vars, {(_ZERO,) * n_vars: Fraction(c)})

    @classmethod
    def variable(cls, n_vars: int, i: int) -> TropicalPolynomial:
        exponent = tuple(Fraction(1) if k == i else _ZERO for k in range(n_vars))
        return cls(n_vars, {exponent: _ZERO})

    # -- tropical operations ------------------------------------------------------------------

    def tropical_add(self, other: TropicalPolynomial, budget: int) -> TropicalPolynomial:
        """``max(F, G)``: union of monomials, keeping the larger coefficient on shared exponents."""
        terms = dict(self.terms)
        for a, c in other.terms.items():
            if a not in terms or c > terms[a]:
                terms[a] = c
        _check_budget(len(terms), budget)
        return TropicalPolynomial(self.n_vars, terms)

    def tropical_mul(self, other: TropicalPolynomial, budget: int) -> TropicalPolynomial:
        """``F + G``: all pairwise sums of monomials (a Minkowski sum of exponent sets)."""
        _check_budget(len(self.terms) * len(other.terms), budget)
        terms: dict[Exponent, Fraction] = {}
        for a1, c1 in self.terms.items():
            for a2, c2 in other.terms.items():
                a = tuple(x + y for x, y in zip(a1, a2, strict=True))
                c = c1 + c2
                if a not in terms or c > terms[a]:
                    terms[a] = c
        return TropicalPolynomial(self.n_vars, terms)

    def tropical_power(self, w: Fraction) -> TropicalPolynomial:
        """``w·F`` (``w ≥ 0``): valid since ``w · max(u, v) = max(w u, w v)`` when ``w ≥ 0``."""
        if w < 0:
            raise ValueError("only nonnegative scalars preserve max")
        if w == 0:
            return TropicalPolynomial.constant(self.n_vars)
        return TropicalPolynomial(
            self.n_vars, {tuple(w * x for x in a): w * c for a, c in self.terms.items()}
        )

    def shift(self, c: Fraction) -> TropicalPolynomial:
        """``F + c``, the tropical product with a constant."""
        return TropicalPolynomial(self.n_vars, {a: v + c for a, v in self.terms.items()})

    # -- evaluation ---------------------------------------------------------------------------

    def __call__(self, x: Sequence[Scalar]) -> Fraction:
        if len(x) != self.n_vars:
            raise ValueError(f"expected {self.n_vars} coordinates, got {len(x)}")
        return max(
            c + sum((ai * xi for ai, xi in zip(a, x, strict=True)), _ZERO)
            for a, c in self.terms.items()
        )

    @property
    def monomial_count(self) -> int:
        """Number of stored monomials (with duplicates merged, redundant ones not yet removed)."""
        return len(self.terms)


def _check_budget(n: int, budget: int) -> None:
    if n > budget:
        raise TermBudgetError(f"{n} monomials exceeds the budget of {budget}")


def _weighted_sum(
    polys: Iterable[tuple[Fraction, TropicalPolynomial]], n_vars: int, budget: int
) -> TropicalPolynomial:
    """``Σ_i w_i P_i`` for nonnegative ``w_i``, skipping zero weights."""
    acc = TropicalPolynomial.constant(n_vars)
    for w, p in polys:
        if w != 0:
            acc = acc.tropical_mul(p.tropical_power(w), budget)
    return acc


def tropicalize(
    net: ExactMLP, budget: int = 100_000
) -> tuple[tuple[TropicalPolynomial, TropicalPolynomial], ...]:
    """Tropical polynomials ``(F_k, G_k)`` with ``net(x)_k = F_k(x) − G_k(x)`` for each output.

    Raises :class:`TermBudgetError` if any intermediate polynomial would have more than
    ``budget`` monomials.
    """
    n = net.input_dim
    fs = [TropicalPolynomial.variable(n, i) for i in range(n)]
    gs = [TropicalPolynomial.constant(n) for _ in range(n)]
    for depth, layer in enumerate(net.layers):
        is_last = depth == len(net.layers) - 1
        w_rows = layer.weight.rows()
        b = layer.bias.column_values()
        new_fs = []
        new_gs = []
        for j, row in enumerate(w_rows):
            pos = [max(w, _ZERO) for w in row]
            neg = [max(-w, _ZERO) for w in row]
            h = _weighted_sum(
                [*zip(pos, fs, strict=True), *zip(neg, gs, strict=True)], n, budget
            ).shift(b[j])
            k = _weighted_sum([*zip(neg, fs, strict=True), *zip(pos, gs, strict=True)], n, budget)
            new_fs.append(h if is_last else h.tropical_add(k, budget))
            new_gs.append(k)
        fs, gs = new_fs, new_gs
    return tuple(zip(fs, gs, strict=True))


def newton_polytope_vertices(poly: TropicalPolynomial) -> frozenset[Exponent]:
    """Vertices of the Newton polytope ``conv{a_k}``, computed exactly with ``cdd.gmp``."""
    exponents = list(poly.terms)
    if len(exponents) == 1:
        return frozenset(exponents)
    rows = [[Fraction(1), *a] for a in exponents]
    mat = cdd.gmp.matrix_from_array(rows, rep_type=cdd.RepType.GENERATOR)
    cdd.gmp.matrix_canonicalize(mat)
    return frozenset(tuple(Fraction(x) for x in r[1:]) for r in mat.array)
