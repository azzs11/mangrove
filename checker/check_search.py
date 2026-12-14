"""Check a certified maximum found by search. Python standard library only; nothing from Mangrove.

    python checker/check_search.py network.json certificate.json

A maximum certificate claims what check_maximum.py does: the largest value on the box of
min_j h_j(f(x)) is exactly M. A bound certificate claims only that it is at most M. The proof cuts
the box into parts. Each part either has a splitting tree, which check_maximum.py follows, or is
dismissed by an upper bound that this program computes itself, in integers.
docs/concepts/certificates.md says why that is enough.
"""

import json
import sys
from fractions import Fraction
from itertools import pairwise
from math import lcm
from pathlib import Path

from check_count import Rejected, combine, hidden_layers, rational, require
from check_maximum import bounded, question, reached

MAXIMUM, BOUND = "mangrove.maximum-search-certificate", "mangrove.bound-certificate"
MOST_BITS = 4096  # a larger request is a mistake, not a proof


def integers(rows):
    """Rows [w..., b] of fractions as (integer rows, their common denominator)."""
    d = lcm(*(v.denominator for row in rows for v in row))
    return [[int(v * d) for v in row] for row in rows], d


def affine_stages(network, objective):
    """The hidden layers as rows [w..., b], then the objective on the last layer's inputs."""
    stages = [
        [
            [*map(rational, row), rational(b)]
            for row, b in zip(la["weight"], la["bias"], strict=True)
        ]
        for la in network["layers"]
    ]
    for before, after in pairwise(stages):
        require(all(len(row) == len(before) + 1 for row in after), "a layer has the wrong width")
    output = stages.pop()
    stages.append([combine(row[:-1], output, row[-1]) for row in objective])
    return stages


def up(a, b):
    """a / b rounded up."""
    return -(-a // b)


def from_above(row, den, earlier, one):
    """An integer b with row . (outputs, 1) / den <= b / one.

    earlier lists (rows, den, ranges) for the stages before, whose last outputs the row reads.
    Going backwards, relu(z) with low <= z <= high is replaced by something that only raises the
    sum. The remaining coefficients multiply outputs of relu, or t in [0, 1]: numbers that are
    never negative, so rounding a coefficient up raises the sum too.
    """
    c = [up(v * one, den) for v in row]
    for rows, d, ranges in reversed(earlier):
        new = [0] * len(rows[0])
        shift = 0
        for a, z, (low, high) in zip(c[:-1], rows, ranges, strict=True):
            if a == 0 or high <= 0:
                continue  # relu(z) = 0
            if low >= 0:
                a *= one  # relu(z) = z  # noqa: PLW2901
            elif a > 0:
                a *= up(high * one, high - low)  # relu(z) <= s (z - low)  # noqa: PLW2901
                shift -= a * low
            elif high > -low:
                a *= one  # relu(z) >= z  # noqa: PLW2901
            else:
                continue  # relu(z) >= 0
            new = [v + a * w for v, w in zip(new, z, strict=True)]
        constant = c[-1] + up(shift, one * one)
        c = [up(v, d * one) for v in new]
        c[-1] += constant
    return c[-1] + sum(v for v in c[:-1] if v > 0)


def upper_bound(stages, fixed, lower, upper, one):
    """An integer b with min_j h_j(f(x)) <= b / one on the box.

    A point of the box is lower + (upper - lower) t with 0 <= t <= 1, so the first stage is
    rewritten to read t. fixed are the stages in integers, which the box does not change.
    """
    first = [
        [w * (hi - lo) for w, lo, hi in zip(row[:-1], lower, upper, strict=True)]
        + [sum((w * lo for w, lo in zip(row[:-1], lower, strict=True)), row[-1])]
        for row in stages[0]
    ]
    local = [integers(first), *fixed[1:]]
    earlier = []
    before = [(0, one)] * len(lower)  # ranges of the numbers the stage reads
    for rows, den in local[:-1]:
        ranges = []
        for row in rows:
            ends = [(w * lo, w * hi) for w, (lo, hi) in zip(row[:-1], before, strict=True)]
            low = (sum(map(min, ends)) + row[-1] * one) // den
            high = up(sum(map(max, ends)) + row[-1] * one, den)
            if low < 0 < high:  # interval arithmetic does not decide it; look further back
                high = min(high, from_above(row, den, earlier, one))
                low = max(low, -from_above([-v for v in row], den, earlier, one))
            ranges.append((low, high))
        earlier.append((rows, den, ranges))
        before = [(max(lo, 0), max(hi, 0)) for lo, hi in ranges]
    rows, den = local[-1]
    return min(from_above(row, den, earlier, one) for row in rows)


def check(network, certificate):
    """The certified maximum, or bound; raises Rejected if any step of the proof fails."""
    kind = certificate.get("format")
    require(kind in (MAXIMUM, BOUND), "not a search certificate")
    hidden_layers(network)  # a ReLU network in the exchange format
    lower, upper, objective = question(network, certificate)
    m = rational(certificate["maximum" if kind == MAXIMUM else "at_most"])
    bits = certificate["bits"]
    require(type(bits) is int and 0 < bits <= MOST_BITS, "bits must be a reasonable integer")
    one = 1 << bits
    stages = affine_stages(network, objective)
    fixed = [integers(rows) for rows in stages]
    parts = iter(certificate["parts"])
    boxes = [(lower, upper)]  # still to be covered
    while boxes:
        lo, hi = boxes.pop()
        part = next(parts, None)
        require(part is not None, "the certificate ends too early")
        if part[0] == "cut":
            axis, at = part[1], rational(part[2])
            require(type(axis) is int and 0 <= axis < len(lo), "no such axis")
            require(lo[axis] < at < hi[axis], "a cut outside its part")
            boxes.append(([*lo[:axis], at, *lo[axis + 1 :]], hi))
            boxes.append((lo, [*hi[:axis], at, *hi[axis + 1 :]]))  # visited first
        elif part[0] == "tree":
            bounded(network, (lo, hi), objective, m, part[1])
        else:
            require(part[0] == "bound", "unknown part")
            require(
                Fraction(upper_bound(stages, fixed, lo, hi, one), one) <= m,
                "a part is dismissed, but its bound is above the maximum",
            )
    require(next(parts, None) is None, "the certificate has unused parts")
    if kind == MAXIMUM:
        reached(network, certificate, (lower, upper), objective, m)
    return m


def main():
    if len(sys.argv) != 3:  # noqa: PLR2004
        sys.exit(__doc__)
    network, certificate = (json.loads(Path(p).read_text("utf-8")) for p in sys.argv[1:])
    try:
        m = check(network, certificate)
    except (Rejected, KeyError, IndexError, TypeError, ValueError, ZeroDivisionError) as error:
        sys.exit(f"REJECTED: {error}")
    claim = "is" if certificate["format"] == MAXIMUM else "is at most"
    print(f"verified: the maximum on the box {claim} {m.numerator}/{m.denominator}")


if __name__ == "__main__":
    main()
