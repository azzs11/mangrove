"""Summary statistics of the study, with their uncertainty (protocol, section "Analysis")."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

__all__ = ["Interval", "cluster_bootstrap", "kendall_tau_b", "pairwise_order", "sign_agreement"]

type Floats = npt.NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class Interval:
    """A point estimate with a percentile bootstrap interval."""

    value: float
    low: float
    high: float

    def excludes_zero(self) -> bool:
        return self.low > 0 or self.high < 0


def cluster_bootstrap(
    values: Floats,
    statistic: Callable[[Floats], float] = lambda v: float(np.mean(v)),
    *,
    resamples: int = 2000,
    level: float = 0.95,
    seed: int = 0,
) -> Interval:
    """Percentile interval for a statistic of ``values[cluster, member, ...]``.

    Clusters (training seeds) are resampled first and members (points) within each drawn cluster
    second. Points under one trained network are not independent draws, so resampling points alone
    would give intervals that are too narrow.
    """
    if values.ndim < 2:  # noqa: PLR2004 (clusters and members)
        raise ValueError("need a cluster axis and a member axis")
    rng = np.random.default_rng(seed)
    n_clusters, n_members = values.shape[:2]
    draws = np.empty(resamples)
    for i in range(resamples):
        drawn = [
            values[c][rng.integers(n_members, size=n_members)]
            for c in map(int, rng.integers(n_clusters, size=(n_clusters,)))
        ]
        draws[i] = statistic(np.stack(drawn))
    tail = (1 - level) / 2
    low, high = np.quantile(draws, [tail, 1 - tail])
    return Interval(statistic(values), float(low), float(high))


def pairwise_order(x: Floats, y: Floats) -> tuple[int, int, int]:
    """(concordant, discordant, tied) pairs; a pair tied in either variable counts as tied."""
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError("need two vectors of one length")
    i, j = np.triu_indices(len(x), k=1)
    product = np.sign(x[i] - x[j]) * np.sign(y[i] - y[j])
    return int((product > 0).sum()), int((product < 0).sum()), int((product == 0).sum())


def kendall_tau_b(x: Floats, y: Floats) -> float:
    """Kendall's τ_b, which corrects for ties; NaN when one variable is constant."""
    concordant, discordant, _ = pairwise_order(x, y)
    i, j = np.triu_indices(len(x), k=1)
    untied_x, untied_y = int((x[i] != x[j]).sum()), int((y[i] != y[j]).sum())
    if untied_x == 0 or untied_y == 0:
        return float("nan")
    return (concordant - discordant) / float(np.sqrt(untied_x * untied_y))


def sign_agreement(a: Floats, b: Floats) -> tuple[int, int]:
    """(agreeing, all) steps of two curves whose direction of change is the same.

    Curves run along the last axis. A step counts when at least one curve moves, so "both flat"
    does not inflate the agreement, and "one flat, one moving" counts against it.
    """
    da, db = np.sign(np.diff(a, axis=-1)), np.sign(np.diff(b, axis=-1))
    moved = (da != 0) | (db != 0)
    return int(((da == db) & moved).sum()), int(moved.sum())
