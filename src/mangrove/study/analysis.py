"""The analysis fixed in ``docs/study/protocol.md``: phases, undercount and trend agreement."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from mangrove.study.stats import Interval, cluster_bootstrap

__all__ = ["Contrast", "Phases", "find_phases", "undercount", "undercount_change"]

type Floats = npt.NDArray[np.float64]
type Verdict = Literal["present", "reversed", "undecided"]

# Protocol: the first minimum is looked for over steps 1 to 10^3.5.
FIRST_MINIMUM_BY = 3_162


@dataclass(frozen=True, slots=True)
class Contrast:
    difference: Interval
    verdict: Verdict


@dataclass(frozen=True, slots=True)
class Phases:
    """Turning points found on one half of the points, contrasts estimated on the other."""

    minimum_step: int
    maximum_step: int
    descent: Contrast
    ascent: Contrast
    second_descent: Contrast

    @property
    def verdicts(self) -> tuple[Verdict, Verdict, Verdict]:
        return self.descent.verdict, self.ascent.verdict, self.second_descent.verdict

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def _contrast(values: Floats, a: int, b: int) -> Contrast:
    """The mean of ``values[..., a] - values[..., b]`` over seeds and points."""
    interval = cluster_bootstrap(values[:, :, a] - values[:, :, b])
    if interval.low > 0:
        return Contrast(interval, "present")
    return Contrast(interval, "reversed" if interval.high < 0 else "undecided")


def find_phases(values: Floats, steps: Sequence[int]) -> Phases:
    """Phases of a measure given as ``values[seed, point, checkpoint]``.

    The extremes of a noisy curve always look like turning points. Locating them on the
    even-indexed points and testing them on the odd ones keeps that selection out of the test.
    """
    s = np.asarray(steps)
    if values.shape[2] != len(s):
        raise ValueError("one value per checkpoint is needed")
    curve = values[:, ::2].mean(axis=(0, 1))
    early = np.flatnonzero((s >= 1) & (s <= FIRST_MINIMUM_BY))
    low = int(early[np.argmin(curve[early])])
    high = low + int(np.argmax(curve[low:]))
    held_out = values[:, 1::2]
    return Phases(
        minimum_step=int(s[low]),
        maximum_step=int(s[high]),
        descent=_contrast(held_out, 0, low),
        ascent=_contrast(held_out, high, low),
        second_descent=_contrast(held_out, high, len(s) - 1),
    )


def _missed_share(pairs: Floats) -> float:
    """``1 - ΣE1 / ΣC`` of ``[..., 2]`` pairs (E1, C); 0 when nothing is cut."""
    total = float(pairs[..., 1].sum())
    return 1 - float(pairs[..., 0].sum()) / total if total else 0.0


def undercount(estimate: Floats, exact: Floats) -> Interval:
    """``1 - ΣE1 / ΣC`` over ``[seed, point]`` arrays; 0 when nothing is cut."""
    return cluster_bootstrap(np.stack([estimate, exact], axis=-1), _missed_share)


def undercount_change(estimate: Floats, exact: Floats) -> tuple[int, int, Interval]:
    """Checkpoints of the smallest and largest undercount, and the difference between the two.

    Arrays are ``[seed, point, checkpoint]``. Comparing every pair of checkpoints would find a
    difference in noise alone, so the pair is picked on the even-indexed points and the difference
    estimated on the odd ones, as in :func:`find_phases`.
    """
    pairs = np.stack([estimate, exact], axis=-1)
    shares = [_missed_share(pairs[:, ::2, k]) for k in range(pairs.shape[2])]
    low, high = int(np.argmin(shares)), int(np.argmax(shares))

    def change(drawn: Floats) -> float:
        return _missed_share(drawn[:, :, 1]) - _missed_share(drawn[:, :, 0])

    return low, high, cluster_bootstrap(pairs[:, 1::2][:, :, [low, high]], change)
