"""The hyperplane-cut local complexity of Humayun et al., and what it estimates, computed exactly.

**The estimator (E1).** Around a point ``x`` take the 2P vertices ``x ± r d_p`` of a cross-polytope
``V`` with orthonormal directions ``d_p``, push them through the network, and count the neurons
whose pre-activation does not have one sign on all of them (arXiv 2402.15555, section 2.2; checked
against the authors' code, ``AhmedImtiazPrio/grok-adversarial`` at ``74d36ce``). Two details come
from that code and not from the paper: one random frame is shared by every point, and the count is
summed over *every* linear layer, output layer included. Output units have no ReLU and bend
nothing, so here they are reported separately.

**What it estimates (C).** The number of hidden neurons whose zero set passes through the interior
of ``V``, so that both activation states occur on full-dimensional parts of ``V``.

**The error is one-sided, E1 ≤ C, on hidden layers.** Suppose neuron ``j`` is positive at one vertex
and negative at another. Its pre-activation is continuous and ``V`` is the closure of its
connected interior, so both open sets ``{z_j > 0}`` and ``{z_j < 0}`` meet the interior, and
``j`` is counted by C. On the first layer ``z_j`` is affine, its extremes over ``V`` are attained
at vertices, and E1 = C. From the second layer on ``z_j`` bends inside ``V`` and can change sign
without doing so between vertices. E1 misses exactly those neurons.

(The estimator compares ``sign`` values, so a pre-activation of exactly 0 at a vertex counts as a
third sign. With weights in general position this does not happen. A neuron whose input is
entirely dead has the constant pre-activation ``b_j`` and is counted by neither.)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from mangrove.exact import QMatrix, exact_from_float
from mangrove.network import ExactMLP, Layer
from mangrove.regions import Domain, enumerate_regions

__all__ = ["ExactLocal", "LocalCount", "hyperplane_cuts", "orthonormal_frame"]

type Floats = npt.NDArray[np.float64]
type Parameters = Sequence[tuple[Floats, Floats]]


def orthonormal_frame(n: int, p: int, seed: int) -> Floats:
    """``p`` random orthonormal columns in R^n: QR of a seeded Gaussian matrix, signs fixed."""
    if not 1 <= p <= n:
        raise ValueError(f"need 1 <= p <= n, got p={p}, n={n}")
    q, r = np.linalg.qr(np.random.default_rng(seed).standard_normal((n, p)))
    return np.asarray(q * np.sign(np.diag(r)), dtype=np.float64)


def hyperplane_cuts(
    parameters: Parameters, points: Floats, frame: Floats, radius: float, *, batch: int = 500
) -> npt.NDArray[np.int64]:
    """E1 per point and linear layer, shape ``(len(points), n_layers)``; last column = outputs.

    ``parameters`` are the ``(W, b)`` of each linear layer. Plain float64, as published.
    """
    offsets = radius * np.concatenate([frame.T, -frame.T])
    out = np.zeros((len(points), len(parameters)), dtype=np.int64)
    for start in range(0, len(points), batch):
        chunk = points[start : start + batch]
        h = (chunk[:, None, :] + offsets[None, :, :]).reshape(-1, points.shape[1])
        for k, (w, b) in enumerate(parameters):
            z = h @ w.T + b
            signs = np.sign(z).reshape(len(chunk), len(offsets), -1)
            out[start : start + batch, k] = (signs != signs[:, :1]).any(axis=1).sum(axis=1)
            h = np.maximum(z, 0.0)
    return out


@dataclass(frozen=True, slots=True)
class LocalCount:
    """Exact structure of the network inside one cross-polytope."""

    regions: int  # Definition 2: full-dimensional activation regions meeting the interior
    cuts: tuple[int, ...]  # C, per hidden layer
    lp_count: int
    seconds: float


class ExactLocal:
    """Exact counts in the neighbourhoods ``x + r·conv(± frame)`` of many points ``x``.

    All points share one frame, so the costly product ``W_1 D`` is formed once. A new centre only
    moves the first bias to ``W_1 x + b_1``. Floats (parameters, frame, centre, radius) enter
    through their exact rational values, so this is the estimator's own neighbourhood and network.
    """

    def __init__(self, net: ExactMLP, frame: Floats, radius: float) -> None:
        self._first = net.layers[0]
        self._rest = net.layers[1:]
        self._restricted = self._first.weight @ QMatrix.from_floats(frame.tolist())
        self._domain = Domain.l1_ball(frame.shape[1], exact_from_float(radius))

    def network_at(self, center: Sequence[float]) -> ExactMLP:
        """The network in the neighbourhood's own P coordinates (decision 003, 3.0)."""
        x = QMatrix.column(exact_from_float(v) for v in center)
        bias = self._first.weight @ x + self._first.bias
        return ExactMLP((Layer(self._restricted, bias), *self._rest))

    @property
    def domain(self) -> Domain:
        return self._domain

    def count(
        self,
        center: Sequence[float],
        *,
        max_regions: int | None = None,
        time_limit: float | None = None,
    ) -> LocalCount:
        """Raises :class:`mangrove.regions.TractabilityLimit` past either limit."""
        net = self.network_at(center)
        enum = enumerate_regions(
            net,
            self._domain,
            lower_dimensional=False,
            max_regions=max_regions,
            time_limit=time_limit,
        )
        cuts = [0] * len(net.hidden_widths)
        for layer, _ in enum.cutting_neurons:
            cuts[layer] += 1
        return LocalCount(len(enum.full_dimensional), tuple(cuts), enum.lp_count, enum.seconds)
