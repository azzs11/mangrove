from fractions import Fraction

import pytest
from hypothesis import given
from hypothesis import strategies as st

from _reference import matmul, rational_matrices
from mangrove.exact import QMatrix, exact_from_float, fraction_to_string, parse_fraction


@given(st.data(), st.integers(1, 4), st.integers(1, 4), st.integers(1, 4))
def test_matmul_matches_fraction_reference(data: st.DataObject, n: int, k: int, m: int) -> None:
    a = data.draw(rational_matrices(n, k))
    b = data.draw(rational_matrices(k, m))
    assert (QMatrix(a) @ QMatrix(b)).rows() == tuple(tuple(r) for r in matmul(a, b))


@given(rational_matrices(3, 2))
def test_rows_round_trip_and_transpose(a: list[list[Fraction]]) -> None:
    q = QMatrix(a)
    assert q.rows() == tuple(tuple(r) for r in a)
    assert q.transpose().rows() == tuple(zip(*a, strict=True))
    assert q.transpose().transpose() == q


@given(rational_matrices(2, 3), rational_matrices(2, 3))
def test_add_sub_inverse(a: list[list[Fraction]], b: list[list[Fraction]]) -> None:
    qa, qb = QMatrix(a), QMatrix(b)
    assert (qa + qb) - qb == qa


def test_floats_are_rejected_inside_exact_code() -> None:
    with pytest.raises(TypeError):
        QMatrix([[0.5]])  # type: ignore[list-item]


def test_shape_errors() -> None:
    with pytest.raises(ValueError, match="ragged"):
        QMatrix([[1, 2], [3]])
    with pytest.raises(ValueError, match="shape mismatch"):
        _ = QMatrix([[1, 2]]) @ QMatrix([[1, 2]])


@given(st.floats(allow_nan=False, allow_infinity=False))
def test_exact_from_float_is_value_exact(x: float) -> None:
    q = exact_from_float(x)
    assert float(q) == x
    assert q.denominator & (q.denominator - 1) == 0


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_exact_from_float_rejects_non_finite(bad: float) -> None:
    with pytest.raises(ValueError, match="non-finite"):
        exact_from_float(bad)


@given(st.fractions())
def test_fraction_text_round_trip(q: Fraction) -> None:
    assert parse_fraction(fraction_to_string(q)) == q


@pytest.mark.parametrize("bad", ["1", "1/0", "1.5/2", "a/b", "1/-2", "/3", ""])
def test_parse_fraction_rejects_malformed(bad: str) -> None:
    with pytest.raises(ValueError, match="not a rational"):
        parse_fraction(bad)
