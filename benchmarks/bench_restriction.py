"""Benchmark the exact subspace restriction (decision 004, A).

Restricting an MNIST-shaped first layer (width 200, 784 inputs) to a P-dimensional subspace is the
dominant arithmetic cost of the local regime. This compares the FLINT-backed QMatrix with a
pure-Fraction implementation of the same product, checks that they agree exactly, and records the
timings with the commit and configuration that produced them.

Output: runs/benchmarks/restriction-<timestamp>.json
"""

from __future__ import annotations

import json
import os
import platform
import statistics
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path

import numpy as np

from mangrove.exact import QMatrix, exact_from_float
from mangrove.subspace import random_directions

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Config:
    width: int = 200
    input_dim: int = 784
    p_values: tuple[int, ...] = (2, 8, 25)
    repeats: int = 3
    seed: int = 0


CONFIG = Config()


def fraction_matmul(a: list[list[Fraction]], b: list[list[Fraction]]) -> list[list[Fraction]]:
    cols = list(zip(*b, strict=True))
    return [[sum((x * y for x, y in zip(r, c, strict=True)), Fraction(0)) for c in cols] for r in a]


def main() -> None:
    rng = np.random.default_rng(CONFIG.seed)
    # float32 weights at PyTorch's default Linear scale, converted exactly.
    bound = 1 / np.sqrt(CONFIG.input_dim)
    w32 = rng.uniform(-bound, bound, (CONFIG.width, CONFIG.input_dim)).astype(np.float32)
    w_rows = [[exact_from_float(x) for x in row] for row in w32.tolist()]
    w = QMatrix(w_rows)

    results = []
    for p in CONFIG.p_values:
        d = random_directions(CONFIG.input_dim, p, seed=CONFIG.seed)
        d_rows = [list(r) for r in d.rows()]
        flint_times, fraction_times = [], []
        for _ in range(CONFIG.repeats):
            t0 = time.perf_counter()
            fast = w @ d
            flint_times.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            slow = fraction_matmul(w_rows, d_rows)
            fraction_times.append(time.perf_counter() - t0)
            if fast.rows() != tuple(tuple(r) for r in slow):
                raise AssertionError("FLINT and Fraction results differ")
        results.append(
            {
                "p": p,
                "flint_seconds_median": statistics.median(flint_times),
                "fraction_seconds_median": statistics.median(fraction_times),
            }
        )

    timestamp = datetime.now(UTC).isoformat(timespec="seconds")
    record = {
        "benchmark": "restriction",
        "commit": os.environ.get("MANGROVE_COMMIT", "unknown"),
        "timestamp": timestamp,
        "machine": platform.machine(),
        "python": platform.python_version(),
        "config": asdict(CONFIG),
        "results": results,
    }
    out_dir = ROOT / "runs" / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"restriction-{timestamp.replace(':', '')}.json"
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
