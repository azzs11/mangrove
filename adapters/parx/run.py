"""Run parx on every network of the suite.

Input:  /suite/<case>/{case.json, network.json}   (exact "p/q" weights)
Output: /out/<case>/parx.json

parx enumerates the full-dimensional activation regions of the hidden layers on all of R^n: a
depth-first search that starts in the region of a seed point and crosses one facet at a time,
with HiGHS (float64) deciding which facets exist. A region survives only if its Chebyshev ball
has radius above 1e-8. Since the full-dimensional cells of a polyhedral subdivision of R^n are
connected through their facets, the search from any seed can reach all of them.

The exact_python finder is called directly on the hidden layers' weights, rounded to float64.
It is the same search compute_partition runs, minus the torch loading step.
"""

from __future__ import annotations

import json
import os
import random
import signal
import time
from fractions import Fraction
from importlib.metadata import version
from pathlib import Path

import numpy as np
from parx.methods.exact_python import find

SUITE, OUT = Path("/suite"), Path("/out")
TIME_LIMIT = int(os.environ.get("CASE_TIME_LIMIT", "600"))


def on_alarm(signum: int, frame: object) -> None:
    raise TimeoutError


def seed_point(n: int) -> np.ndarray:
    # A fixed random point lies on no fold with probability one; the origin often does.
    rng = random.Random(0)
    return np.array([[rng.uniform(-0.5, 0.5) for _ in range(n)]])


def partition(layers: list[dict], n: int) -> dict:
    hidden = layers[:-1]
    weights = [np.array([[float(Fraction(v)) for v in r] for r in h["weight"]]) for h in hidden]
    biases = [np.array([float(Fraction(b)) for b in h["bias"]]) for h in hidden]
    found = find(weights, biases, seed_point(n))
    # Centroids are Chebyshev centres, written exactly as the floats they are.
    centroids = [[Fraction(float(v)) for v in c] for c in found.centroids]
    return {
        "count": len(found.patterns),
        "centroids": [[f"{q.numerator}/{q.denominator}" for q in c] for c in centroids],
        "patterns": ["".join("1" if b else "0" for b in p) for p in found.patterns],
        "bounded": [bool(b) for b in found.bounded],
    }


def main() -> None:
    signal.signal(signal.SIGALRM, on_alarm)
    for directory in sorted(p for p in SUITE.iterdir() if (p / "case.json").is_file()):
        spec = json.loads((directory / "case.json").read_text())
        layers = json.loads((directory / "network.json").read_text())["layers"]
        run: dict = {"mode": "float64"}
        start = time.perf_counter()
        signal.alarm(TIME_LIMIT)
        try:
            run |= {"status": "ok", **partition(layers, spec["input_dim"])}
        except TimeoutError:
            run["status"] = "timeout"
        except Exception as exc:  # any failure of the tool is a result to report
            run |= {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
        finally:
            signal.alarm(0)
        run["seconds"] = time.perf_counter() - start
        target = OUT / directory.name / "parx.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        doc = {
            "tool": "parx",
            "revision": version("parx"),
            "case": directory.name,
            "time_limit_seconds": TIME_LIMIT,
            "runs": [run],
        }
        target.write_text(json.dumps(doc, indent=1) + "\n")
        print(directory.name, run.get("count", run["status"]), flush=True)


if __name__ == "__main__":
    main()
