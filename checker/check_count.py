"""Check a certified region count. Python standard library only; nothing from Mangrove.

    python checker/check_count.py network.json certificate.json

If this prints "verified", the ReLU network in network.json has exactly the stated number of
full-dimensional activation regions on the box [-h, h]^n. docs/concepts/certificates.md says why.
All arithmetic is exact (fractions.Fraction).
"""

import json
import sys
from fractions import Fraction
from pathlib import Path


class Rejected(Exception):  # noqa: N818 (a verdict, not a malfunction)
    """The certificate does not prove its claim."""


def require(condition, message):
    if not condition:
        raise Rejected(message)


def rational(text):
    require(isinstance(text, str), "numbers must be 'p/q' strings")
    p, q = text.split("/")
    return Fraction(int(p), int(q))


def combine(weights, rows, constant=Fraction(0)):
    """sum of w * row, plus a constant. A row [a_1, ..., a_n, c] stands for a.x + c."""
    total = [Fraction(0)] * len(rows[0])
    for w, row in zip(weights, rows, strict=True):
        if w:
            total = [t + w * r for t, r in zip(total, row, strict=True)]
    total[-1] += constant
    return total


def hidden_layers(network):
    """(weight rows, biases) of every layer that is followed by a ReLU."""
    require(network.get("format") == "mangrove.network", "not a network file")
    require(network.get("activation") == "relu", "not a ReLU network")
    layers = [
        ([[rational(w) for w in row] for row in la["weight"]], [rational(b) for b in la["bias"]])
        for la in network["layers"][:-1]
    ]
    require(layers, "the network has no hidden layer")
    return layers


def box_rows(lower, upper):
    """x_k - lower_k >= 0 then upper_k - x_k >= 0, for each input in order."""
    n = len(lower)
    rows = []
    for k in range(n):
        x = [Fraction(int(i == k)) for i in range(n + 1)]
        rows += [combine([1], [x], -lower[k]), combine([-1], [x], upper[k])]
    return rows


def walk(layers, box, nodes, leaf):
    """Follow the splitting tree over the box; call leaf(node, rows, hidden) at every leaf.

    rows are the cell's inequalities g >= 0 and hidden the last hidden layer's outputs on it,
    as affine rows. Raises Rejected if a step of the proof fails. Returns the number of leaves.
    """
    n = len(layers[0][0][0])
    inputs = [[Fraction(int(i == k)) for i in range(n + 1)] for k in range(n)]
    nodes = iter(nodes)
    leaves = 0
    # Cells still to visit: (layer, its pre-activations, states so far in it, inequalities).
    stack = [(0, [combine(w, inputs, b) for w, b in zip(*layers[0], strict=True)], [], box)]
    while stack:
        k, z, states, rows = stack.pop()
        if len(states) == len(z) and k + 1 < len(layers):
            outputs = [
                r if on else [Fraction(0)] * (n + 1) for r, on in zip(z, states, strict=True)
            ]
            z = [combine(w, outputs, b) for w, b in zip(*layers[k + 1], strict=True)]
            k, states = k + 1, []
        node = next(nodes, None)
        require(node is not None, "the certificate ends too early")
        if len(states) == len(z):
            require(node[0] == "leaf", "expected a leaf")
            point = [rational(v) for v in node[1]]
            require(len(point) == n, "a point has the wrong dimension")
            for row in rows:  # strictly inside, except where the inequality is constant
                value = sum(a * v for a, v in zip(row, [*point, 1], strict=True))
                require(value > 0 or (value == 0 and not any(row[:-1])), "a point is not inside")
            hidden = [r if on else [Fraction(0)] * (n + 1) for r, on in zip(z, states, strict=True)]
            leaf(node, rows, hidden)
            leaves += 1
            continue
        row = z[len(states)]
        minus = [-v for v in row]
        if node[0] == "split":
            # Both sides of a constant could share a point, and one region would be counted twice.
            require(any(row[:-1]), "a constant pre-activation cannot split a cell")
            stack.append((k, z, [*states, False], [*rows, minus]))
            stack.append((k, z, [*states, True], [*rows, row]))  # visited first
            continue
        require(node[0] in ("on", "off"), "unknown node")
        on = node[0] == "on"
        # The other side is where `opposite` is positive. Show that it is never positive here.
        nonpositive(opposite=minus if on else row, rows=rows, multipliers=node[1])
        # A pre-activation that is zero throughout means "off" by convention.
        require(not on or any(row), "a neuron that is always zero cannot be on")
        stack.append((k, z, [*states, on], [*rows, row if on else minus]))
    require(next(nodes, None) is None, "the certificate has unused nodes")
    return leaves


def nonpositive(opposite, rows, multipliers):
    """Check that opposite + sum(factor * rows[index]) is a constant <= 0, so opposite <= 0."""
    total = list(opposite)
    for index, text in multipliers:
        factor = rational(text)
        require(type(index) is int and 0 <= index < len(rows), "no such inequality")
        require(factor >= 0, "a multiplier is negative")
        total = [t + factor * r for t, r in zip(total, rows[index], strict=True)]
    require(not any(total[:-1]), "the multipliers do not cancel the variables")
    require(total[-1] <= 0, "the multipliers prove nothing")


def check(network, certificate):
    """The certified number of regions; raises Rejected if any step of the proof fails."""
    require(certificate.get("format") == "mangrove.count-certificate", "not a certificate")
    layers = hidden_layers(network)
    n = len(layers[0][0][0])
    h = rational(certificate["half_width"])
    require(h > 0, "the box is empty")
    leaves = walk(layers, box_rows([-h] * n, [h] * n), certificate["nodes"], lambda *_: None)
    require(leaves == certificate["regions"], f"the proof gives {leaves} regions, not the claim")
    return leaves


def main():
    if len(sys.argv) != 3:  # noqa: PLR2004
        sys.exit(__doc__)
    network, certificate = (json.loads(Path(p).read_text("utf-8")) for p in sys.argv[1:])
    try:
        count = check(network, certificate)
    except (Rejected, KeyError, IndexError, TypeError, ValueError, ZeroDivisionError) as error:
        sys.exit(f"REJECTED: {error}")
    print(f"verified: {count} activation regions on [-h, h]^n, h = {certificate['half_width']}")


if __name__ == "__main__":
    main()
