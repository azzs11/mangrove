"""Check a certified maximum. Python standard library only; nothing from Mangrove.

    python checker/check_maximum.py network.json certificate.json

If this prints "verified", the largest value on the box prod [lower_k, upper_k] of
min_j h_j(f(x)), where each h_j(y) = <c_j, y> + d_j is a row [c_j..., d_j] of the certificate's
"objective", is exactly the stated M: it is at most M everywhere on the box, and equals M at the
certificate's point. With the single row y_0, "f <= t on the box" holds exactly when M <= t; an
unsafe set given by h_j(y) >= 0 for all j meets the box exactly when M >= 0.
docs/concepts/certificates.md says why. All arithmetic is exact (fractions.Fraction).
"""

import itertools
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


def question(network, certificate):
    """The certificate's box and objective rows, checked for shape."""
    n = len(network["layers"][0]["weight"][0])
    outputs = len(network["layers"][-1]["bias"])
    objective = [[rational(v) for v in row] for row in certificate["objective"]]
    require(objective, "the objective is empty")
    require(all(len(r) == outputs + 1 for r in objective), "an objective row has the wrong length")
    lower = [rational(v) for v in certificate["lower"]]
    upper = [rational(v) for v in certificate["upper"]]
    require(len(lower) == len(upper) == n, "the box has the wrong dimension")
    require(all(lo < hi for lo, hi in zip(lower, upper, strict=True)), "the box is empty")
    return lower, upper, objective


def bounded(network, box, objective, m, nodes):
    """Follow a splitting tree that proves min_j h_j(f(x)) <= m on the box."""
    layers = hidden_layers(network)
    last = network["layers"][-1]
    out_w = [[rational(w) for w in row] for row in last["weight"]]
    out_b = [rational(b) for b in last["bias"]]

    def bound(node, rows, hidden):
        # On this leaf each h_j is affine. With weights mu_j >= 0 summing to 1, show that
        # sum mu_j h_j - m <= 0 throughout the leaf; then min_j h_j <= m there.
        require(len(node) == 4, "a leaf has no bound")  # noqa: PLR2004
        outputs = [combine(w, hidden, b) for w, b in zip(out_w, out_b, strict=True)]
        mu = [rational(v) for v in node[3]]
        require(len(mu) == len(objective), "one weight per objective row")
        require(
            all(v >= 0 for v in mu) and sum(mu) == 1, "the weights are not a convex combination"
        )
        h = [combine(r[:-1], outputs, r[-1]) for r in objective]
        nonpositive(opposite=combine(mu, h, -m), rows=rows, multipliers=node[2])

    walk(layers, box_rows(*box), nodes, bound)


def reached(network, certificate, box, objective, m):
    """Check that the certificate's point lies in the box and that the objective is m there."""
    lower, upper = box
    point = [rational(v) for v in certificate["point"]]
    require(len(point) == len(lower), "the point has the wrong dimension")
    inside = all(lo <= x <= hi for lo, x, hi in zip(lower, point, upper, strict=True))
    require(inside, "the point is outside the box")
    y = forward(network, point)
    value = min(sum((c * v for c, v in zip(r[:-1], y, strict=True)), r[-1]) for r in objective)
    require(value == m, "the objective at the point is not the maximum")


def check(network, certificate):
    """The certified maximum; raises Rejected if any step of the proof fails."""
    require(certificate.get("format") == "mangrove.maximum-certificate", "not a certificate")
    lower, upper, objective = question(network, certificate)
    m = rational(certificate["maximum"])
    bounded(network, (lower, upper), objective, m, certificate["nodes"])
    reached(network, certificate, (lower, upper), objective, m)
    return m


def check_grid(network, certificate):
    """The maximum certified by a grid: every part checked, and the parts tile the box."""
    require(
        certificate.get("format") == "mangrove.maximum-grid-certificate", "not a grid certificate"
    )
    lower = [rational(v) for v in certificate["lower"]]
    upper = [rational(v) for v in certificate["upper"]]
    cuts = [[rational(v) for v in c] for c in certificate["cuts"]]
    require(len(cuts) == len(lower) == len(upper), "one list of cuts per axis")
    for c, lo, hi in zip(cuts, lower, upper, strict=True):
        require(c[0] == lo and c[-1] == hi, "the cuts do not span the box")
        require(all(a < b for a, b in itertools.pairwise(c)), "the cuts are not increasing")
    # The parts must be the grid's cells, each once, in product order; then their closures cover
    # the box, and the largest part maximum is the maximum on the box.
    cells = [([], [])]
    for c in cuts:
        cells = [([*lo, c[i]], [*hi, c[i + 1]]) for lo, hi in cells for i in range(len(c) - 1)]
    parts = certificate["parts"]
    require(len(parts) == len(cells), "the parts do not match the grid")
    maxima = []
    for part, (lo, hi) in zip(parts, cells, strict=True):
        require([rational(v) for v in part["lower"]] == lo, "a part is not its grid cell")
        require([rational(v) for v in part["upper"]] == hi, "a part is not its grid cell")
        require(part["objective"] == certificate["objective"], "a part has another objective")
        maxima.append(check(network, part))
    m = rational(certificate["maximum"])
    require(max(maxima) == m, "the maximum is not the largest part maximum")
    return m


def main():
    if len(sys.argv) != 3:  # noqa: PLR2004
        sys.exit(__doc__)
    network, certificate = (json.loads(Path(p).read_text("utf-8")) for p in sys.argv[1:])
    grid = certificate.get("format") == "mangrove.maximum-grid-certificate"
    try:
        m = (check_grid if grid else check)(network, certificate)
    except (Rejected, KeyError, IndexError, TypeError, ValueError, ZeroDivisionError) as error:
        sys.exit(f"REJECTED: {error}")
    print(f"verified: the maximum on the box is {m.numerator}/{m.denominator}")


if __name__ == "__main__":
    main()
