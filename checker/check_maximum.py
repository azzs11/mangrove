"""Check a certified maximum. Python standard library only; nothing from Mangrove.

    python checker/check_maximum.py network.json certificate.json

If this prints "verified", the largest value of the ReLU network's single output on the box
prod [lower_k, upper_k] is exactly the stated maximum M: f <= M everywhere on the box, and the
certificate's point is in the box with f = M. So "f <= t on the box" holds exactly when M <= t.
docs/concepts/certificates.md says why. All arithmetic is exact (fractions.Fraction).
"""

import json
import sys
from fractions import Fraction
from pathlib import Path

from check_count import (
    Rejected,
    box_rows,
    combine,
    hidden_layers,
    nonpositive,
    rational,
    require,
    walk,
)


def forward(network, x):
    """The network's output at x, exactly."""
    h = list(x)
    layers = network["layers"]
    for k, la in enumerate(layers):
        z = [
            sum((rational(w) * v for w, v in zip(row, h, strict=True)), rational(b))
            for row, b in zip(la["weight"], la["bias"], strict=True)
        ]
        h = z if k + 1 == len(layers) else [max(v, Fraction(0)) for v in z]
    return h


def check(network, certificate):
    """The certified maximum; raises Rejected if any step of the proof fails."""
    require(certificate.get("format") == "mangrove.maximum-certificate", "not a certificate")
    layers = hidden_layers(network)
    last = network["layers"][-1]
    require(len(last["weight"]) == 1, "the network must have one output")
    out_w = [rational(w) for w in last["weight"][0]]
    out_b = rational(last["bias"][0])
    lower = [rational(v) for v in certificate["lower"]]
    upper = [rational(v) for v in certificate["upper"]]
    require(len(lower) == len(upper) == len(layers[0][0][0]), "the box has the wrong dimension")
    require(all(lo < hi for lo, hi in zip(lower, upper, strict=True)), "the box is empty")
    m = rational(certificate["maximum"])

    def bound(node, rows, hidden):
        # On this leaf f is the affine row below; show f - M <= 0 throughout the leaf.
        f = combine(out_w, hidden, out_b)
        require(len(node) == 3, "a leaf has no bound")  # noqa: PLR2004
        nonpositive(opposite=[*f[:-1], f[-1] - m], rows=rows, multipliers=node[2])

    walk(layers, box_rows(lower, upper), certificate["nodes"], bound)
    point = [rational(v) for v in certificate["point"]]
    require(len(point) == len(lower), "the point has the wrong dimension")
    require(
        all(lo <= x <= hi for lo, x, hi in zip(lower, point, upper, strict=True)),
        "the point is outside the box",
    )
    require(forward(network, point) == [m], "the output at the point is not the maximum")
    return m


def main():
    if len(sys.argv) != 3:  # noqa: PLR2004
        sys.exit(__doc__)
    network, certificate = (json.loads(Path(p).read_text("utf-8")) for p in sys.argv[1:])
    try:
        m = check(network, certificate)
    except (Rejected, KeyError, IndexError, TypeError, ValueError, ZeroDivisionError) as error:
        sys.exit(f"REJECTED: {error}")
    print(f"verified: the maximum on the box is {m.numerator}/{m.denominator}")


if __name__ == "__main__":
    main()
