"""Counting regions by uniform sampling (E2, decision 003, 3.6).

Draw points uniformly from a box and count the distinct activation patterns seen. Almost surely
every point lies in the interior of a region, so the result is a lower bound on R2 (Definition
2) that rises to it with the number of points. A region of relative volume ``v`` is missed by
``N`` points with probability ``(1 - v)^N``, so the missed ones are the small ones.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from mangrove.study.local_complexity import Parameters

__all__ = ["sampled_region_counts"]


def _patterns(parameters: Parameters, x: npt.NDArray[np.float64]) -> npt.NDArray[np.uint8]:
    bits = []
    h = x
    for w, b in parameters[:-1]:
        z = h @ w.T + b
        bits.append(z > 0)
        h = np.maximum(z, 0.0)
    return np.packbits(np.concatenate(bits, axis=1), axis=1)


def sampled_region_counts(
    parameters: Parameters, half_width: float, sizes: Sequence[int], seed: int
) -> list[int]:
    """Distinct patterns among the first ``N`` of one seeded sample of ``[-h, h]^n``, per ``N``.

    The samples are nested, so the counts are non-decreasing in ``N``.
    """
    n = parameters[0][0].shape[1]
    rng = np.random.default_rng(seed)
    points = rng.uniform(-half_width, half_width, size=(max(sizes), n))
    packed = _patterns(parameters, points)
    _, first_seen = np.unique(packed, axis=0, return_index=True)
    return [int((first_seen < size).sum()) for size in sizes]
