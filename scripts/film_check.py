"""Check films on trained networks against the enumerator (extension E1, trained half).

Each network is trained with checkpoints every ``SPACING`` steps; between consecutive
checkpoints the weights are taken to move in a straight line, and the film of that motion is
computed. Within every interval between events the enumerator, run at two random rational
times, must find exactly the regions the film says are there, and the film must start and end
on the enumerator's regions at the checkpoints. This is the same test the unit tests run on
random weights, on weights that training actually produces.

Writes ``runs/films/<commit>/check.json``. A failed comparison is recorded, not raised, so one
run reports all of them.
"""

from __future__ import annotations

import json
import os
import random
import sys
import time
from collections.abc import Callable
from fractions import Fraction
from itertools import pairwise
from pathlib import Path
from typing import Any

import torch

from mangrove.kinetics import DegenerateMotionError, region_events
from mangrove.network import ExactMLP, Layer, Pattern
from mangrove.regions import Domain, enumerate_regions
from mangrove.training import build_mlp, toy_dataset, train

ROOT = Path(__file__).resolve().parents[1]
STEPS, SPACING, LEARNING_RATE = 600, 100, 0.01
# (dataset, width, depth): narrow enough that every interval is enumerated in seconds.
NETS = [
    (data, width, depth, seed)
    for data in ("moons", "circles")
    for width, depth in ((4, 1), (8, 1), (4, 2))
    for seed in (0, 1)
]
BOX = Domain.box(2, Fraction(-1), Fraction(1))  # the box the training data is scaled to


def oracle(net: ExactMLP) -> frozenset[Pattern]:
    return frozenset(
        r.pattern for r in enumerate_regions(net, BOX, lower_dimensional=False).full_dimensional
    )


def blend(a: ExactMLP, b: ExactMLP, t: Fraction) -> ExactMLP:
    return ExactMLP(
        tuple(
            Layer(x.weight.scale(1 - t) + y.weight.scale(t), x.bias.scale(1 - t) + y.bias.scale(t))
            for x, y in zip(a.layers, b.layers, strict=True)
        )
    )


def check_segment(a: ExactMLP, b: ExactMLP, rng: random.Random) -> dict[str, Any]:
    """Film one straight motion and compare it with the enumerator; returns a record."""
    start = time.perf_counter()
    film = region_events(a, b)
    problems = []
    now = film.start
    if now != oracle(a):
        problems.append("start differs")
    marks = [Fraction(0), *(t for e in film.events for t in (e.after, e.before)), Fraction(1)]
    for k in range(len(film.events) + 1):
        lo, hi = marks[2 * k], marks[2 * k + 1]
        for _ in range(2):
            t = lo + (hi - lo) * Fraction(rng.randint(1, 999), 1000)
            if oracle(blend(a, b, t)) != now:
                problems.append(f"interval {k} differs at t = {t}")
        if k < len(film.events):
            e = film.events[k]
            now = (now - e.died) | e.born
    if now != oracle(b):
        problems.append("end differs")
    return {
        "events": len(film.events),
        "counts": list(film.counts),
        "problems": problems,
        "seconds": round(time.perf_counter() - start, 2),
    }


def collector(nets: list[ExactMLP]) -> Callable[[int, torch.nn.Sequential], None]:
    def keep(_step: int, model: torch.nn.Sequential) -> None:
        nets.append(ExactMLP.from_torch(model))

    return keep


def main() -> int:
    commit = os.environ.get("MANGROVE_COMMIT", "unknown")
    out = ROOT / "runs" / "films" / commit
    out.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for data, width, depth, seed in NETS:
        name = f"{data}-w{width}-d{depth}-s{seed}"
        x, _, y, _ = toy_dataset(data, seed)
        torch.use_deterministic_algorithms(True)
        torch.set_num_threads(1)
        torch.manual_seed(seed)  # as scripts/study_global.py, so these are the study's networks
        nets: list[ExactMLP] = []
        train(
            build_mlp(2, width, depth),
            x,
            y,
            steps=STEPS,
            learning_rate=LEARNING_RATE,
            checkpoints=range(0, STEPS + 1, SPACING),
            on_checkpoint=collector(nets),
        )
        rng = random.Random(name)
        for i, (a, b) in enumerate(pairwise(nets)):
            segment = f"{i * SPACING}-{(i + 1) * SPACING}"
            try:
                record = check_segment(a, b, rng)
            except DegenerateMotionError as exc:
                record = {"refused": str(exc), "problems": []}
            records.append({"net": name, "steps": segment, **record})
            print(name, segment, record.get("events", "refused"), record["problems"], flush=True)
    failed = [r for r in records if r["problems"]]
    summary = {
        "commit": commit,
        "steps": STEPS,
        "spacing": SPACING,
        "segments": len(records),
        "refused": sum("refused" in r for r in records),
        "events": sum(int(r.get("events", 0)) for r in records),
        "failed": len(failed),
        "records": records,
    }
    (out / "check.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(f"{len(records)} segments, {summary['events']} events, {len(failed)} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
