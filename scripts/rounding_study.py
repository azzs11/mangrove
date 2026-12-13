"""Anatomy of rounding (extension E3), as docs/study/rounding.md says.

    python scripts/rounding_study.py           # measure every network and bit width (resumes)
    python scripts/rounding_study.py report    # the analysis; writes report.json

Output: runs/study/<commit>/rounding/<name>.json and report.json beside them.
"""

from __future__ import annotations

import json
import random
import signal
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np
import torch
from scipy.stats import beta
from study_common import SAFETY_SECONDS, run_jobs, study_dir, write_json

from mangrove.kinetics import DegenerateMotionError, region_events
from mangrove.network import ExactMLP
from mangrove.regions import Domain, TractabilityLimit, enumerate_regions
from mangrove.rounding import disagreement_area, quantise
from mangrove.study.stats import cluster_bootstrap
from mangrove.training import build_mlp, toy_dataset, train

STEPS, LEARNING_RATE, MAX_REGIONS = 3000, 1e-2, 20_000  # as the global study
WIDTHS, DEPTHS, SEEDS = (2, 4, 8, 16, 32), (1, 2, 3), range(5)
BITS = (8, 6, 4, 3, 2)
CHECK_BITS, CHECK_POINTS, CHECK_LEVEL = 4, 100_000, 0.999
BOX = Domain.box(2)


@dataclass(frozen=True, slots=True)
class Job:
    dataset: str
    depth: int
    width: int
    seed: int

    @property
    def name(self) -> str:
        return f"{self.dataset}-d{self.depth}-w{self.width}-s{self.seed}"  # as the global study


def on_alarm(signum: int, frame: object) -> None:
    raise TimeoutError


def limited[T](compute: Callable[[], T]) -> T:
    """Run under the study's safety limit; TimeoutError past it."""
    signal.signal(signal.SIGALRM, on_alarm)
    signal.alarm(int(SAFETY_SECONDS))
    try:
        return compute()
    finally:
        signal.alarm(0)


def regions(net: ExactMLP) -> int:
    enum = enumerate_regions(net, BOX, lower_dimensional=False, max_regions=MAX_REGIONS)
    return len(enum.full_dimensional)


def positive(net: ExactMLP, points: list[list[Fraction]]) -> list[bool]:
    return [net(x)[0] > 0 for x in points]


def sampled_share(a: ExactMLP, b: ExactMLP, seed: int) -> tuple[int, int]:
    """Disagreements among uniform random rational points of the box, decided exactly."""
    rng = random.Random(seed)
    hits = 0
    for _ in range(CHECK_POINTS):
        x = [Fraction(rng.randint(-(10**9), 10**9), 10**9) for _ in range(2)]
        hits += (a(x)[0] > 0) != (b(x)[0] > 0)
    return hits, CHECK_POINTS


def measure(net: ExactMLP, bits: int, test: list[list[Fraction]], seed: int) -> dict[str, Any]:
    q = quantise(net, bits)
    start = time.perf_counter()
    row: dict[str, Any] = {"bits": bits}
    try:
        area = limited(lambda: disagreement_area(net, q, max_regions=MAX_REGIONS))
        film = limited(lambda: region_events(net, q))
        row |= {
            "area": f"{area.numerator}/{area.denominator}",
            "share": float(area / 4),
            "flips": float(np.mean(np.array(positive(net, test)) != np.array(positive(q, test)))),
            "changes": sum(len(e.born) + len(e.died) for e in film.events),
            "events": len(film.events),
            "regions": [regions(net), regions(q)],
        }
        if bits == CHECK_BITS:
            row["sampled"] = sampled_share(net, q, seed)
    except (TractabilityLimit, TimeoutError, DegenerateMotionError) as exc:
        row["censored"] = f"{type(exc).__name__}: {exc}"[:300]
    row["seconds"] = round(time.perf_counter() - start, 2)
    return row


def work(job: Job) -> str:
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    x_tr, x_te, y_tr, _ = toy_dataset(job.dataset, job.seed)
    torch.manual_seed(job.seed)  # as scripts/study_global.py: the same network
    model = train(
        build_mlp(2, job.width, job.depth), x_tr, y_tr, steps=STEPS, learning_rate=LEARNING_RATE
    )
    net = ExactMLP.from_torch(model)
    test = [[Fraction(float(v)) for v in p] for p in x_te]
    rows = [measure(net, b, test, job.seed) for b in BITS]
    write_json(
        study_dir() / "rounding" / f"{job.name}.json",
        {**{k: getattr(job, k) for k in ("dataset", "depth", "width", "seed")}, "bits": rows},
    )
    return f"{job.name}: " + " ".join(f"{r['bits']}:{r.get('share', 'c')}" for r in rows)


def interval(values: np.ndarray, statistic: Callable[[np.ndarray], float]) -> dict[str, float]:
    i = cluster_bootstrap(values, statistic)
    return {"value": i.value, "low": i.low, "high": i.high}


def report() -> int:
    folder = study_dir() / "rounding"
    docs = [json.loads(p.read_text()) for p in sorted(folder.glob("*-s[0-9].json"))]
    by_bits = [{r["bits"]: r for r in d["bits"]} for d in docs]
    censored = [
        {
            "network": f"{d['dataset']}-d{d['depth']}-w{d['width']}-s{d['seed']}",
            "bits": b,
            "why": r["censored"],
        }
        for d, rows in zip(docs, by_bits, strict=True)
        for b, r in rows.items()
        if "censored" in r
    ]
    complete = [rows for rows in by_bits if not any("censored" in r for r in rows.values())]
    share = np.array([[[rows[b]["share"] for b in BITS]] for rows in complete])  # (net, 1, bits)
    col = {b: i for i, b in enumerate(BITS)}

    def change(lo: int, hi: int) -> Callable[[np.ndarray], float]:
        return lambda v: float(np.mean(v[..., col[hi]] - v[..., col[lo]]))

    pairs = ((2, 3), (3, 4), (4, 6), (6, 8))
    r1 = {f"{lo}->{hi}": interval(share, change(lo, hi)) for lo, hi in pairs}
    fit_bits = [b for b in BITS if b >= 3]  # noqa: PLR2004 (the protocol's range)
    positive_nets = share[np.all(share[..., [col[b] for b in fit_bits]] > 0, axis=(1, 2))]

    def slope(v: np.ndarray) -> float:
        y = np.log2(v[..., [col[b] for b in fit_bits]]).reshape(-1, len(fit_bits)).mean(axis=0)
        return float(np.polyfit(fit_bits, y, 1)[0])

    flips = np.array(
        [[[rows[CHECK_BITS]["flips"], rows[CHECK_BITS]["share"]]] for rows in complete]
    )
    r4_nets = [rows[8] for rows in complete if rows[8]["share"] == 0]
    r4 = np.array([[[float(r["changes"] > 0)]] for r in r4_nets])
    misses = 0
    for rows in complete:
        hits, n = rows[CHECK_BITS]["sampled"]
        tail = (1 - CHECK_LEVEL) / 2
        low = beta.ppf(tail, hits, n - hits + 1) if hits else 0.0
        high = beta.ppf(1 - tail, hits + 1, n - hits) if hits < n else 1.0
        misses += not low <= rows[CHECK_BITS]["share"] <= high
    result = {
        "networks": len(docs),
        "complete": len(complete),
        "censored": censored,
        "second_method_misses": misses,
        "R1_mean_change": r1,
        "R2_slope": interval(positive_nets, slope) if len(positive_nets) else None,
        "R2_networks": len(positive_nets),
        "R3_flips_over_share": interval(
            flips, lambda v: float(v[..., 0].mean() / v[..., 1].mean())
        ),
        "R4_share_with_changes": interval(r4, lambda v: float(v.mean())) if len(r4) else None,
        "R4_networks": len(r4_nets),
    }
    write_json(folder / "report.json", result)
    print(json.dumps(result, indent=1))
    return 0


def main() -> int:
    if sys.argv[1:] == ["report"]:
        return report()
    jobs = [
        Job(d, L, w, s) for d in ("moons", "circles") for w in WIDTHS for L in DEPTHS for s in SEEDS
    ]
    done = study_dir() / "rounding"
    run_jobs(work, [j for j in jobs if not (done / f"{j.name}.json").is_file()])
    return 0


if __name__ == "__main__":
    sys.exit(main())
