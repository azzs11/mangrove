"""What checkpoints miss (extension E2): film every training step, as docs/study/checkpoints.md
says.

    python scripts/checkpoint_films.py            # film the networks of the protocol (resumes)
    python scripts/checkpoint_films.py pilot      # the width-16 pilot, seed 100, not a result
    python scripts/checkpoint_films.py report     # the analysis; writes report.json

Each network's file holds its regions at step 0 and every event of every step, so the regions at
any step, and so any checkpoint schedule, can be recovered without filming again.
Output: runs/study/<commit>/checkpoints/<name>.json and report.json beside them.
"""

from __future__ import annotations

import json
import signal
import sys
import time
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import numpy as np
import torch
from study_common import PILOT_SEED, SAFETY_SECONDS, run_jobs, study_dir, write_json

from mangrove.kinetics import DegenerateMotionError, region_events
from mangrove.network import ExactMLP, Pattern
from mangrove.study.grokking import checkpoint_steps
from mangrove.study.stats import cluster_bootstrap
from mangrove.training import build_mlp, toy_dataset, train

STEPS, LEARNING_RATE, MAX_REGIONS = 3000, 1e-2, 20_000  # as the global study
WIDTHS, DEPTHS, SEEDS = (2, 4, 8), (1, 2), range(5)
SCHEDULES = {
    "S1": checkpoint_steps(STEPS, 8),
    "S2": [0, 10, 30, 100, 300, 1000, 3000],
    "U10": list(range(0, STEPS + 1, 10)),
    "U100": list(range(0, STEPS + 1, 100)),
    "U1000": list(range(0, STEPS + 1, 1000)),
}
EARLY = 100


@dataclass(frozen=True, slots=True)
class Job:
    dataset: str
    width: int
    depth: int
    seed: int

    @property
    def name(self) -> str:
        return f"{self.dataset}-d{self.depth}-w{self.width}-s{self.seed}"  # as the global study


def bits(p: Pattern) -> str:
    return "".join("1" if b else "0" for layer in p for b in layer)


def on_alarm(signum: int, frame: object) -> None:
    raise TimeoutError


def work(job: Job) -> str:
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    x, _, y, _ = toy_dataset(job.dataset, job.seed)
    torch.manual_seed(job.seed)  # as scripts/study_global.py: the same trajectory
    nets: list[ExactMLP] = []
    train(
        build_mlp(2, job.width, job.depth),
        x,
        y,
        steps=STEPS,
        learning_rate=LEARNING_RATE,
        checkpoints=range(STEPS + 1),
        on_checkpoint=lambda _s, m: nets.append(ExactMLP.from_torch(m)),
    )
    signal.signal(signal.SIGALRM, on_alarm)
    start, steps, censored = time.perf_counter(), [], None
    first: frozenset[Pattern] | None = None
    joined = True
    previous_end: frozenset[Pattern] | None = None
    for s, (a, b) in enumerate(pairwise(nets)):
        signal.alarm(int(SAFETY_SECONDS))
        try:
            film = region_events(a, b)
        except DegenerateMotionError as exc:
            censored = f"step {s}: degenerate motion ({exc})"
        except TimeoutError:
            censored = f"step {s}: over {SAFETY_SECONDS:.0f} s"
        finally:
            signal.alarm(0)
        if censored:
            break
        if max(film.counts) > MAX_REGIONS:
            censored = f"step {s}: over {MAX_REGIONS} regions"
            break
        first = film.start if first is None else first
        joined &= previous_end is None or previous_end == film.start
        previous_end = film.end
        steps.append([[sorted(map(bits, e.born)), sorted(map(bits, e.died))] for e in film.events])
    write_json(
        study_dir() / "checkpoints" / f"{job.name}.json",
        {
            **{k: getattr(job, k) for k in ("dataset", "width", "depth", "seed")},
            "censored": censored,
            "films_join": joined,
            "start": sorted(map(bits, first or ())),
            "steps": steps,
            "seconds": time.perf_counter() - start,
        },
    )
    return f"{job.name}: {sum(map(len, steps))} events" + (
        f", censored: {censored}" if censored else ""
    )


def regions_at(doc: dict[str, Any]) -> tuple[list[frozenset[str]], list[int]]:
    """Regions at every step, and the number of changes in every step."""
    now = frozenset(doc["start"])
    at, changes = [now], []
    for events in doc["steps"]:
        c = 0
        for born, died in events:
            now = (now - set(died)) | set(born)
            c += len(born) + len(died)
        at.append(now)
        changes.append(c)
    return at, changes


def summarise(doc: dict[str, Any]) -> dict[str, Any]:
    at, changes = regions_at(doc)
    total = sum(changes)
    out: dict[str, Any] = {"C": total, "early": sum(changes[:EARLY])}
    for name, marks in SCHEDULES.items():
        visible = sum(len(at[a] ^ at[b]) for a, b in pairwise(marks))
        transient = 0
        for a, b in pairwise(marks):
            born = {p for events in doc["steps"][a:b] for e in events for p in e[0]}
            transient += len(born - at[a] - at[b])
        out[name] = {"V": visible, "transient": transient}
    return out


def global_mismatch(doc: dict[str, Any]) -> str | None:
    """The network's name if its film counts differ from the global study's at S2, else None."""
    name = Job(doc["dataset"], doc["width"], doc["depth"], doc["seed"]).name
    path = study_dir() / "global" / f"{name}.json"
    if not path.is_file():
        return f"{name}: no global result"
    at, _ = regions_at(doc)
    for row in json.loads(path.read_text())["checkpoints"]:
        if row["status"] == "ok" and row["r2"] != len(at[row["step"]]):
            return f"{name}: step {row['step']}"
    return None


def pooled(rows: list[dict[str, Any]], key: str) -> dict[str, float]:
    """1 - ΣV/ΣC over networks, with a cluster bootstrap over networks."""
    values = np.array([[[r[key]["V"], r["C"]]] for r in rows], dtype=float)
    interval = cluster_bootstrap(values, lambda v: 1 - v[..., 0].sum() / v[..., 1].sum())
    return {"value": interval.value, "low": interval.low, "high": interval.high}


def report() -> int:
    folder = study_dir() / "checkpoints"
    docs = [json.loads(p.read_text()) for p in sorted(folder.glob("*-s[0-9]*.json"))]
    docs = [d for d in docs if d["seed"] != PILOT_SEED]
    kept = [d for d in docs if not d["censored"]]
    rows = [summarise(d) | {"width": d["width"]} for d in kept]
    mismatches = [name for d in kept if (name := global_mismatch(d))]
    early = np.array([[[r["early"], r["C"]]] for r in rows], dtype=float)
    share = cluster_bootstrap(early, lambda v: v[..., 0].sum() / v[..., 1].sum())
    result = {
        "networks": len(docs),
        "censored": [
            {"width": d["width"], "seed": d["seed"], "why": d["censored"]}
            for d in docs
            if d["censored"]
        ],
        "films_join": all(d["films_join"] for d in kept),
        "global_study_mismatches": mismatches,
        "invisible": {k: pooled(rows, k) for k in SCHEDULES},
        "invisible_by_width": {
            w: pooled([r for r in rows if r["width"] == w], "S1")
            for w in WIDTHS
            if any(r["width"] == w for r in rows)
        },
        "early_share": {"value": share.value, "low": share.low, "high": share.high},
        "per_network": rows,
    }
    write_json(folder / "report.json", result)
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "networks",
                    "films_join",
                    "global_study_mismatches",
                    "invisible",
                    "early_share",
                )
            },
            indent=1,
        )
    )
    return 0


def main() -> int:
    if sys.argv[1:] == ["report"]:
        return report()
    if sys.argv[1:] == ["pilot"]:
        jobs = [Job(d, 16, 2, PILOT_SEED) for d in ("moons", "circles")]
    else:
        jobs = [
            Job(d, w, L, s)
            for d in ("moons", "circles")
            for w in WIDTHS
            for L in DEPTHS
            for s in SEEDS
        ]
    done = study_dir() / "checkpoints"
    run_jobs(work, [j for j in jobs if not (done / f"{j.name}.json").is_file()])
    return 0


if __name__ == "__main__":
    sys.exit(main())
