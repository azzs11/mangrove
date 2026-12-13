"""Exact rational matrices.

Everything geometric in Mangrove is computed over the rationals. Matrix arithmetic is delegated to
FLINT's ``fmpq_mat``, which does products and solves in C; the rest of the code
base sees only :class:`QMatrix` and :class:`fractions.Fraction`. Keeping FLINT behind this one
module means a suspected arithmetic bug can be cross-checked against the pure-``Fraction``
reference used in the tests.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from fractions import Fraction
from typing import Any, SupportsFloat

import flint

type Scalar = Fraction | int

__all__ = ["QMatrix", "Scalar", "exact_from_float", "fraction_to_string", "parse_fraction"]


def exact_from_float(value: SupportsFloat) -> Fraction:
    """Return the rational number a binary float denotes, with no rounding.

    Every finite IEEE-754 value is ``m / 2^k`` for integers ``m`` and ``k``, so the conversion is
    exact. Signed zero maps to 0, which is the same real number.
    """
    x = float(value)
    if not math.isfinite(x):
        raise ValueError(f"non-finite value {x!r} has no rational counterpart")
    return Fraction(x)


def fraction_to_string(q: Fraction) -> str:
    """Canonical ``"p/q"`` text form used by the exchange format."""
    return f"{q.numerator}/{q.denominator}"


def parse_fraction(text: str) -> Fraction:
    """Inverse of :func:`fraction_to_string`; rejects anything that is not ``"p/q"``."""
    num, sep, den = text.partition("/")
    if not sep or not num.lstrip("-").isdigit() or not den.isdigit() or int(den) == 0:
        raise ValueError(f"not a rational of the form 'p/q': {text!r}")
    return Fraction(int(num), int(den))


def _to_fmpq(x: Scalar) -> Any:
    if isinstance(x, bool) or not isinstance(x, int | Fraction):
        raise TypeError(f"expected int or Fraction, got {type(x).__name__}")
    q = Fraction(x)
    return flint.fmpq(q.numerator, q.denominator)


def _to_fraction(x: Any) -> Fraction:
    return Fraction(int(x.p), int(x.q))


class QMatrix:
    """An immutable matrix over the rationals.

    Floats are rejected on construction: a float reaching this point would mean some value was
    computed in floating point, which the oracle must never do silently. Use
    :func:`exact_from_float` at the boundary instead.
    """

    __slots__ = ("_m",)

    def __init__(self, rows: Sequence[Sequence[Scalar]]) -> None:
        n_rows = len(rows)
        n_cols = len(rows[0]) if n_rows else 0
        if any(len(r) != n_cols for r in rows):
            raise ValueError("ragged rows")
        flat = [_to_fmpq(x) for r in rows for x in r]
        self._m = flint.fmpq_mat(n_rows, n_cols, flat)

    @classmethod
    def _wrap(cls, m: Any) -> QMatrix:
        out = cls.__new__(cls)
        out._m = m
        return out

    @classmethod
    def zeros(cls, n_rows: int, n_cols: int) -> QMatrix:
        return cls._wrap(flint.fmpq_mat(n_rows, n_cols))

    @classmethod
    def column(cls, values: Iterable[Scalar]) -> QMatrix:
        return cls([[v] for v in values])

    @classmethod
    def from_floats(cls, rows: Sequence[Sequence[SupportsFloat]]) -> QMatrix:
        """Exact conversion of a float matrix (each entry via :func:`exact_from_float`)."""
        return cls([[exact_from_float(x) for x in r] for r in rows])

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self._m.nrows()), int(self._m.ncols()))

    def __getitem__(self, index: tuple[int, int]) -> Fraction:
        i, j = index
        n_rows, n_cols = self.shape
        if not (0 <= i < n_rows and 0 <= j < n_cols):
            raise IndexError(index)
        return _to_fraction(self._m[i, j])

    def rows(self) -> tuple[tuple[Fraction, ...], ...]:
        return tuple(tuple(_to_fraction(x) for x in r) for r in self._m.tolist())

    def column_values(self, j: int = 0) -> tuple[Fraction, ...]:
        n_rows, _ = self.shape
        return tuple(self[i, j] for i in range(n_rows))

    def transpose(self) -> QMatrix:
        return QMatrix._wrap(self._m.transpose())

    def columns(self, indices: Sequence[int]) -> QMatrix:
        """The sub-matrix made of the given columns, in order."""
        n_rows, _ = self.shape
        return QMatrix([[self[i, j] for j in indices] for i in range(n_rows)])

    def keep_rows(self, keep: Sequence[bool]) -> QMatrix:
        """The product ``D A`` with ``D = diag(keep)``: rows not kept become zero."""
        n_rows, n_cols = self.shape
        if len(keep) != n_rows:
            raise ValueError(f"need {n_rows} flags, got {len(keep)}")
        out = flint.fmpq_mat(self._m)
        for i in range(n_rows):
            if not keep[i]:
                for j in range(n_cols):
                    out[i, j] = 0
        return QMatrix._wrap(out)

    def __matmul__(self, other: QMatrix) -> QMatrix:
        if self.shape[1] != other.shape[0]:
            raise ValueError(f"shape mismatch {self.shape} @ {other.shape}")
        return QMatrix._wrap(self._m * other._m)

    def __add__(self, other: QMatrix) -> QMatrix:
        if self.shape != other.shape:
            raise ValueError(f"shape mismatch {self.shape} + {other.shape}")
        return QMatrix._wrap(self._m + other._m)

    def __sub__(self, other: QMatrix) -> QMatrix:
        if self.shape != other.shape:
            raise ValueError(f"shape mismatch {self.shape} - {other.shape}")
        return QMatrix._wrap(self._m - other._m)

    def scale(self, c: Scalar) -> QMatrix:
        return QMatrix._wrap(self._m * _to_fmpq(c))

    def inverse(self) -> QMatrix:
        """Exact inverse; raises ``ZeroDivisionError`` if the matrix is singular."""
        return QMatrix._wrap(self._m.inv())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, QMatrix):
            return NotImplemented
        return self.shape == other.shape and bool(self._m == other._m)

    def __hash__(self) -> int:
        return hash((self.shape, self.rows()))

    def __repr__(self) -> str:
        return f"QMatrix({[[str(x) for x in r] for r in self.rows()]})"
