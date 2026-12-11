"""Restricting a network to a low-dimensional affine subspace of its input space.

For an affine map ``t ↦ x0 + D t`` with ``D`` of shape (n, P), the composite ``t ↦ N(x0 + D t)``
is again a ReLU network: only the first layer changes, to

    W1' = W1 D,    b1' = W1 x0 + b1,

and every pre-activation of the restricted network at ``t`` equals the corresponding
pre-activation of the original at ``x0 + D t``. Activation patterns, and therefore regions,
of the restricted network are exactly the original regions intersected with the subspace. This
is what makes exact local counts tractable for high-dimensional inputs (decision 003, 3.0).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from mangrove.exact import QMatrix, Scalar
from mangrove.network import ExactMLP, Layer

__all__ = ["Neighbourhood", "random_directions", "restrict"]


def restrict(net: ExactMLP, x0: Sequence[Scalar], directions: QMatrix) -> ExactMLP:
    """The network ``t ↦ net(x0 + directions · t)``, exactly."""
    n, _ = directions.shape
    if n != net.input_dim:
        raise ValueError(f"directions have {n} rows, network input dimension is {net.input_dim}")
    if len(x0) != n:
        raise ValueError(f"base point has dimension {len(x0)}, expected {n}")
    first = net.layers[0]
    new_first = Layer(
        weight=first.weight @ directions,
        bias=first.weight @ QMatrix.column(x0) + first.bias,
    )
    return ExactMLP((new_first, *net.layers[1:]))


def random_directions(n: int, p: int, seed: int) -> QMatrix:
    """``p`` random orthonormal directions in R^n, as exact rationals (decision 004, B).

    The columns come from the QR factorisation of a seeded Gaussian matrix in float64, then are
    converted exactly. They are orthonormal only to float precision. That is enough, because the
    estimator and the oracle both use these same exact values, so they see the same neighbourhood.
    """
    if not 1 <= p <= n:
        raise ValueError(f"need 1 <= p <= n, got p={p}, n={n}")
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.standard_normal((n, p)))
    # Fix QR's sign ambiguity so the result depends only on the seed, not the LAPACK build.
    q = q * np.sign(np.diag(r))
    return QMatrix.from_floats(q.tolist())


@dataclass(frozen=True, slots=True)
class Neighbourhood:
    """The cross-polytope ``conv{x0 ± r d_p : p = 1..P}`` used by local-complexity estimators.

    In subspace coordinates ``t`` it is the ℓ1 ball ``{t : Σ|t_p| ≤ r}``, whose vertices are
    ``±r e_p``. Restricting the network with :func:`restrict` and counting regions inside that
    ball gives exact local counts in the estimator's own neighbourhood.
    """

    center: tuple[Fraction, ...]
    directions: QMatrix
    radius: Fraction

    def __post_init__(self) -> None:
        if self.radius <= 0:
            raise ValueError("radius must be positive")
        if self.directions.shape[0] != len(self.center):
            raise ValueError("directions and center disagree on the input dimension")

    @property
    def dim(self) -> int:
        return self.directions.shape[1]

    def vertices(self) -> tuple[tuple[Fraction, ...], ...]:
        """The 2P vertices in input space, exactly: ``x0 + r d_p`` and ``x0 − r d_p``."""
        out = []
        for p in range(self.dim):
            d = self.directions.column_values(p)
            for sign in (1, -1):
                out.append(
                    tuple(c + sign * self.radius * di for c, di in zip(self.center, d, strict=True))
                )
        return tuple(out)

    def local_network(self, net: ExactMLP) -> ExactMLP:
        """The network in subspace coordinates ``t`` (see :func:`restrict`)."""
        return restrict(net, self.center, self.directions)
