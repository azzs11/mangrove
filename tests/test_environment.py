"""Checks that the toolchain gives the exact arithmetic the oracle depends on.

These are not tests of Mangrove's own logic. They fail fast if the container was built against a
float-only cddlib, or if a library change breaks the exactness assumptions in decision 003.
"""

from fractions import Fraction
from struct import pack

import cdd.gmp
from hypothesis import given
from hypothesis import strategies as st


@given(st.floats(width=32, allow_nan=False, allow_infinity=False))
def test_float32_weights_are_exact_dyadic_rationals(w: float) -> None:
    # Decision 003 (3.1a) relies on every float32 being exactly m / 2^k, so converting to
    # Fraction loses no value. The only bits it drops are the sign of zero: -0.0 becomes 0,
    # which is the same real number and so defines the same hyperplanes and regions.
    q = Fraction(w)
    assert q.denominator & (q.denominator - 1) == 0
    assert float(q) == w
    if w != 0:
        assert pack("<f", float(q)) == pack("<f", w)


def test_cdd_gmp_lp_is_exact() -> None:
    # Maximise x + y subject to x <= 1/3, y <= 1/7, x >= 0, y >= 0.
    # Rows are [b, -A] for A x <= b, cddlib's H-representation convention.
    rows = [
        [Fraction(1, 3), Fraction(-1), Fraction(0)],
        [Fraction(1, 7), Fraction(0), Fraction(-1)],
        [Fraction(0), Fraction(1), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(1)],
        [Fraction(0), Fraction(1), Fraction(1)],  # objective row: 0 + x + y
    ]
    lp = cdd.gmp.linprog_from_array(rows, obj_type=cdd.LPObjType.MAX)
    cdd.gmp.linprog_solve(lp)
    assert lp.status == cdd.LPStatusType.OPTIMAL
    assert lp.obj_value == Fraction(10, 21)
    assert isinstance(lp.obj_value, Fraction)
