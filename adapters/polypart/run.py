"""Run polypart on every one-hidden-layer network of the suite (decisions 002 and 006).

Input:  /suite/<case>/{case.json, network.json}   (exact "p/q" weights)
Output: /out/<case>/polypart.json

The activation regions of a one-hidden-layer network on a box are the full-dimensional cells of
the arrangement {w_j · x + b_j = 0}, cut by the box. That is the problem polypart solves, in exact
rationals throughout. It splits by vertex enumeration where the oracle solves LPs, so the two
share cddlib's arithmetic but not an algorithm. Deeper networks are skipped: their second layer
bends, and is not an arrangement.

Each cell is reported through the mean of its vertices, an exact interior point.
"""

from __future__ import annotations

import json
import os
import signal
import time
from fractions import Fraction
from importlib.metadata import version
from pathlib import Path

from polypart import Hyperplane, Polytope, build_partition_tree

SUITE, OUT = Path("/suite"), Path("/out")
TIME_LIMIT = int(os.environ.get("CASE_TIME_LIMIT", "600"))
HIDDEN_AND_OUTPUT = 2


def on_alarm(signum: int, frame: object) -> None:
    raise TimeoutError


def to_string(q) -> str:
    return f"{q.numerator}/{q.denominator}"


def leaf_centroids(tree) -> list[list[str]]:
    centroids, stack = [], [tree.root]
    while stack:
        node = stack.pop()
        if node.children:
            stack.extend(node.children)
        else:
            centroids.append([to_string(v) for v in node.centroid])
    return centroids


def partition(layer: dict, n: int, h: Fraction) -> dict:
    """Cells of the first layer's arrangement on the box [-h, h]^n."""
    normals = [[Fraction(v) for v in row] for row in layer["weight"]]
    biases = [Fraction(b) for b in layer["bias"]]
    unit = [[Fraction(int(i == k)) for k in range(n)] for i in range(n)]
    box = Polytope([*unit, *([-v for v in row] for row in unit)], [h] * (2 * n))
    # polypart writes a hyperplane as normal · x = offset.
    planes = [Hyperplane(w, -b) for w, b in zip(normals, biases, strict=True)]
    tree, count = build_partition_tree(box, planes)
    return {"count": count, "centroids": leaf_centroids(tree)}


def main() -> None:
    signal.signal(signal.SIGALRM, on_alarm)
    for directory in sorted(p for p in SUITE.iterdir() if (p / "case.json").is_file()):
        spec = json.loads((directory / "case.json").read_text())
        layers = json.loads((directory / "network.json").read_text())["layers"]
        if len(layers) != HIDDEN_AND_OUTPUT:
            continue
        half_width = spec["slice"]["half_width"]
        run: dict = {"mode": "exact", "box_half_width": half_width}
        start = time.perf_counter()
        signal.alarm(TIME_LIMIT)
        try:
            result = partition(layers[0], spec["input_dim"], Fraction(half_width))
            run |= {"status": "ok", **result}
        except TimeoutError:
            run["status"] = "timeout"
        except Exception as exc:  # any failure of the tool is a result to report
            run |= {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
        finally:
            signal.alarm(0)
        run["seconds"] = time.perf_counter() - start
        target = OUT / directory.name / "polypart.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        doc = {
            "tool": "polypart",
            "revision": version("polypart"),
            "case": directory.name,
            "time_limit_seconds": TIME_LIMIT,
            "runs": [run],
        }
        target.write_text(json.dumps(doc, indent=1) + "\n")
        print(directory.name, run.get("count", run["status"]), flush=True)


if __name__ == "__main__":
    main()
