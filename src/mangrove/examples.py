"""Small hand-worked networks with known region counts.

Each is built so its counts can be checked by hand. They serve as unit-test fixtures and as the
degenerate part of the conformance suite (decision 006). Several violate general position on
purpose: tools that assume genericity should be tested where the assumption fails.
"""

from __future__ import annotations

from mangrove.network import ExactMLP

__all__ = [
    "concurrent_lines",
    "dead_neurons",
    "duplicated_neurons",
    "stargalla_figure_1",
    "two_cones",
]


def stargalla_figure_1() -> ExactMLP:
    """f(x, y) = max(-y, min(0, -x)) = -relu(x) + relu(relu(x) - relu(y) + relu(-y)).

    The activation regions are the four open quadrants, with the first one split by y = x: 5
    full-dimensional regions. The rays {x > 0, y = 0} and {x ≤ 0, y = 0} carry patterns of their
    own, so R1 = 7 and R2 = 5. f has three affine pieces, -y, 0 and -x, each connected, so
    R4 = R5 = R6 = 3. These are the values of Stargalla, Hertrich and Reichman's Figure 1
    (arXiv 2505.16716).
    """
    # Layer 1: h = (relu(x), relu(y), relu(-y)). Layer 2: k = relu(h1 - h2 + h3), and relu(h1),
    # which equals h1. Output: -h1 + k.
    return ExactMLP.from_float_parameters(
        [[[1, 0], [0, 1], [0, -1]], [[1, -1, 1], [1, 0, 0]], [[1, -1]]],
        [[0, 0, 0], [0, 0], [0]],
    )


def two_cones() -> ExactMLP:
    """f = min(relu(x), relu(-y)) + min(relu(-x), relu(y)), with min(a, b) = a - relu(a - b).

    f = 0 exactly on the closed quadrants {x, y ≥ 0} and {x, y ≤ 0}, which meet only at the
    origin. Its other pieces are x and -y on the fourth quadrant, and -x and y on the second.
    The zero piece is one closed connected set but two open ones, so R6 = R5 = 5 and R4 = 6:
    the smallest separation of Definitions 4 and 5.
    """
    # Layer 1: a = relu(x), b = relu(-y), c = relu(-x), d = relu(y).
    # Layer 2: relu(a - b), relu(c - d), relu(a) = a, relu(c) = c.
    # Output: a - relu(a - b) + c - relu(c - d).
    return ExactMLP.from_float_parameters(
        [
            [[1, 0], [0, -1], [-1, 0], [0, 1]],
            [[1, -1, 0, 0], [0, 0, 1, -1], [1, 0, 0, 0], [0, 0, 1, 0]],
            [[-1, -1, 1, 1]],
        ],
        [[0, 0, 0, 0], [0, 0, 0, 0], [0]],
    )


def concurrent_lines() -> ExactMLP:
    """relu(x) + relu(y) + relu(x - y): three lines through the origin, so 6 regions, not 7."""
    return ExactMLP.from_float_parameters(
        [[[1, 0], [0, 1], [1, -1]], [[1, 1, 1]]], [[0, 0, 0], [0]]
    )


def duplicated_neurons() -> ExactMLP:
    """Two neurons, one repeated and one positively rescaled, whose outgoing weights are 0.

    The function and its regions are those of the first two neurons alone. A tool that treats
    each neuron as a separate hyperplane in general position will over-count.
    """
    return ExactMLP.from_float_parameters(
        [[[1, 2], [-1, 1], [1, 2], [2, 4]], [[1, -1, 0, 0]]],
        [[0.5, 0, 0.5, 1], [0]],
    )


def dead_neurons() -> ExactMLP:
    """Two neurons with zero weights (one always off, one always on) and a live one on x = 0."""
    return ExactMLP.from_float_parameters([[[0, 0], [0, 0], [1, 0]], [[1, 1, 1]]], [[0, 1, 0], [0]])
