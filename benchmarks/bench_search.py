"""How far the exact maximum reaches: enumeration of every region against branch and bound.

Two parts. First, banknote classifiers (four inputs, trained as in the global study) of growing
width, on a box around a test point: `box_maximum` visits every region, `search_maximum` bisects.
Where both finish they must return the same rational number. Second, ACAS Xu network 1_1 (five
inputs, six layers of 50) with property 3 of Katz et al. (CAV 2017) on its full box. Every
certificate is confirmed by checker/check_search.py, whose time is recorded too.

Output: runs/benchmarks/search-<timestamp>.json. The ACAS Xu network comes from `make data`.
"""

from __future__ import annotations

import gzip
import importlib
import json
import os
import platform
import sys
import tempfile
import time
from datetime import UTC, datetime
from fractions import Fraction as Q
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "checker")]

import torch  # noqa: E402
from study_global import split  # noqa: E402

from mangrove.exam import box_maximum, float32  # noqa: E402
from mangrove.io import Provenance, dumps  # noqa: E402
from mangrove.network import ExactMLP  # noqa: E402
from mangrove.onnx_reader import read_onnx  # noqa: E402
from mangrove.regions import TractabilityLimit  # noqa: E402
from mangrove.search import prove_at_most, search_maximum  # noqa: E402
from mangrove.training import build_mlp, train  # noqa: E402

checker: Any = importlib.import_module("check_search")

WIDTHS, DEPTHS, RADIUS = (8, 16, 32, 64, 128), (2, 3), Q(1, 5)
STEPS, LEARNING_RATE = 3000, 1e-2
TIME_LIMIT = 120.0
ACAS_LIMIT = 600.0

# Property 3: on this box, output 0 must not be the smallest. It is violated where
# h_j = y_j - y_0 >= 0 for every j >= 1; proving max min_j h_j < 0 shows that it holds.
ACAS_LOWER = [Q(v) for v in ("-0.303531156", "-0.009549297", "0.493380324", "0.3", "0.3")]
ACAS_UPPER = [Q(v) for v in ("-0.298552812", "0.009549297", "0.5", "0.5", "0.5")]
ACAS_OBJECTIVE = [(tuple(Q((k == j) - (k == 0)) for k in range(5)), Q(0)) for j in range(1, 5)]
ACAS_AT_MOST = Q(-1, 1000)


def timed(call: Any) -> tuple[Any, float]:
    start = time.perf_counter()
    try:
        result = call()
    except TractabilityLimit:
        result = None
    return result, time.perf_counter() - start


def confirm(net: ExactMLP, certificate: dict[str, Any]) -> dict[str, Any]:
    """The standalone checker's verdict, on what would be read back from the files."""
    text = json.dumps(certificate)
    network = json.loads(dumps(net, Provenance(source="bench_search")))
    value, seconds = timed(lambda: checker.check(network, json.loads(text)))
    kinds = [part[0] for part in certificate["parts"]]
    return {
        "checked_value": f"{value.numerator}/{value.denominator}",
        "check_seconds": seconds,
        "certificate_bytes": len(text),
        "parts": {kind: kinds.count(kind) for kind in ("cut", "bound", "tree")},
    }


def banknote(width: int, depth: int) -> dict[str, Any]:
    x_tr, x_te, y_tr, _ = split("banknote", 0)
    torch.manual_seed(0)
    model = train(build_mlp(4, width, depth), x_tr, y_tr, steps=STEPS, learning_rate=LEARNING_RATE)
    net = ExactMLP.from_torch(model)
    lower = [float32(Q(float(c)) - RADIUS) for c in x_te[0]]
    upper = [float32(Q(float(c)) + RADIUS) for c in x_te[0]]
    every, t_every = timed(lambda: box_maximum(net, lower, upper, time_limit=TIME_LIMIT))
    found, t_found = timed(lambda: search_maximum(net, lower, upper, time_limit=TIME_LIMIT))
    row: dict[str, Any] = {
        "network": f"banknote-d{depth}-w{width}",
        "regions": every.regions if every else None,
        "enumeration_seconds": t_every if every else None,
        "search_seconds": t_found if found else None,
    }
    if found:
        row |= confirm(net, found)
        if every and every.value != Q(row["checked_value"]):
            raise AssertionError(f"{row['network']}: the two maxima differ")
    return row


def acas() -> dict[str, Any]:
    packed = ROOT / "data" / "ACASXU_run2a_1_1_batch_2000.onnx.gz"
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "acas.onnx"
        path.write_bytes(gzip.decompress(packed.read_bytes()))
        net = read_onnx(path)
    proof, seconds = timed(
        lambda: prove_at_most(
            net,
            ACAS_LOWER,
            ACAS_UPPER,
            ACAS_AT_MOST,
            objective=ACAS_OBJECTIVE,
            time_limit=ACAS_LIMIT,
        )
    )
    row: dict[str, Any] = {"network": "acasxu-1-1, property 3", "search_seconds": None}
    if proof:
        row |= {"search_seconds": seconds, **confirm(net, proof)}
    return row


def main() -> None:
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    results = []
    for job in [*((w, d) for d in DEPTHS for w in WIDTHS), None]:
        row = acas() if job is None else banknote(*job)
        print(json.dumps(row), flush=True)
        results.append(row)
    stamp = datetime.now(UTC).isoformat(timespec="seconds").replace(":", "")
    out = ROOT / "runs" / "benchmarks" / f"search-{stamp}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "commit": os.environ.get("MANGROVE_COMMIT", "unknown"),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "time_limit": TIME_LIMIT,
        "results": results,
    }
    out.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
