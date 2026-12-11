# SPDX-License-Identifier: GPL-3.0-or-later
"""Run canonicalpoly on every conformance case that asks for it (decision 006).

Input:  /suite/<case>/{case.json, network.json}
Output: /out/<case>/canonicalpoly.json, or canonicalpoly-fixed.json for the fixed variant

canonicalpoly computes the vertices of the canonical polyhedral complex of a ReLU network on R^n,
with each vertex's sign sequence over all neurons, the output neuron included (its zero set is
the decision boundary). The adapter builds a module whose forward pass returns every layer's
pre-activations, which is the interface ``get_full_complex`` expects, and reports the vertices.
The network is evaluated in float32: canonicalpoly builds its sign tensors in float32 and
rejects float64 models. Suite weights come from float32 training or are small dyadic
rationals, so float32 holds them exactly; the adapter checks this and refuses otherwise.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from fractions import Fraction
from pathlib import Path
from queue import Empty
from typing import Any

import torch

TIME_LIMIT = float(os.environ.get("CASE_TIME_LIMIT", "600"))
FIXED = os.environ.get("CANONICALPOLY_VARIANT", "published") == "fixed"
MODE = "float32-fixed" if FIXED else "float32"
RESULT = "canonicalpoly-fixed.json" if FIXED else "canonicalpoly.json"


def parse_q(s: str) -> Fraction:
    p, q = s.split("/")
    return Fraction(int(p), int(q))


def exact_float32(values: list[Any]) -> torch.Tensor:
    """float32 tensor of exact rationals (a vector or a matrix); raises if any value is not
    exactly a float32, since the comparison with the oracle assumes the same weights."""
    is_matrix = isinstance(values[0], list)
    floats = (
        [[float(v) for v in row] for row in values] if is_matrix else [float(v) for v in values]
    )
    t = torch.tensor(floats, dtype=torch.float32)
    flat = [v for row in values for v in row] if is_matrix else list(values)
    if [Fraction(v) for v in t.flatten().tolist()] != flat:
        raise ValueError("a weight is not exactly representable in float32")
    return t


class Network(torch.nn.Module):
    """ReLU MLP whose forward pass returns every layer's pre-activation, like canonicalpoly's own
    ``NeuralNetwork`` classes, but for any depth."""

    def __init__(self, doc: dict[str, Any]) -> None:
        super().__init__()
        self.layers = torch.nn.ModuleList()
        for layer in doc["layers"]:
            w = exact_float32([[parse_q(v) for v in row] for row in layer["weight"]])
            b = exact_float32([parse_q(v) for v in layer["bias"]])
            lin = torch.nn.Linear(w.shape[1], w.shape[0])
            with torch.no_grad():
                lin.weight.copy_(w)
                lin.bias.copy_(b)
            self.layers.append(lin)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        x = x.to(torch.float32).flatten(1)
        out = []
        for k, lin in enumerate(self.layers):
            x = lin(x)
            out.append(x)
            if k < len(self.layers) - 1:
                x = torch.relu(x)
        return tuple(out)


def compute(case_dir: str, queue: Any) -> None:
    try:
        from polyhedra import cx  # noqa: PLC0415 (GPL code, imported only in this process)

        doc = json.loads((Path(case_dir) / "network.json").read_text())
        model = Network(doc).eval()
        t0 = time.perf_counter()
        with torch.no_grad():
            ss_dict, _, _ = cx.get_full_complex(model, device="cpu", mode="solve")
        seconds = time.perf_counter() - t0
        # canonicalpoly finds a vertex once for every region it bounds and means to deduplicate
        # by keying a dict on the sign sequence. Its key, tuple(ss.int()), is a tuple of 0-d
        # tensors, which hash by identity, so nothing is merged. Deduplicating on the sign
        # sequence as integers does what that code intends; the first point found is kept.
        unique: dict[tuple[int, ...], list[float]] = {}
        for ss, point in ss_dict.items():
            unique.setdefault(tuple(int(s) for s in ss), [float(v) for v in point.tolist()])
        vertices = [{"point": p, "signs": list(s)} for s, p in unique.items()]
        queue.put(
            {"status": "ok", "count": len(vertices), "vertices": vertices, "seconds": seconds}
        )
    except Exception as exc:
        queue.put(
            {
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}"[:500],
                "traceback": traceback.format_exc(limit=-4)[-3000:],
            }
        )


def await_result(proc: Any, queue: Any, t0: float) -> dict[str, Any]:
    """Read before joining: a child blocked writing a large result to the pipe never exits."""
    while time.perf_counter() - t0 < TIME_LIMIT:
        try:
            result: dict[str, Any] = queue.get(timeout=1.0)
        except Empty:
            if not proc.is_alive() and queue.empty():
                return {"status": "error", "error": f"exited with code {proc.exitcode}"}
            continue
        proc.join(10)
        return result
    proc.kill()
    proc.join()
    return {"status": "timeout", "seconds": time.perf_counter() - t0}


def main() -> int:
    ctx = mp.get_context("fork")
    for case_dir in sorted(p for p in Path("/suite").iterdir() if (p / "case.json").is_file()):
        spec = json.loads((case_dir / "case.json").read_text())
        if "canonicalpoly" not in spec["tools"]:
            continue
        queue = ctx.Queue()
        proc = ctx.Process(target=compute, args=(str(case_dir), queue))
        t0 = time.perf_counter()
        proc.start()
        run = await_result(proc, queue, t0)
        out = {
            "tool": "canonicalpoly",
            "revision": os.environ.get("CANONICALPOLY_REVISION", "unknown"),
            "torch": torch.__version__,
            "case": case_dir.name,
            "time_limit_seconds": TIME_LIMIT,
            "runs": [{"mode": MODE, **run}],
        }
        (Path("/out") / case_dir.name).mkdir(parents=True, exist_ok=True)
        (Path("/out") / case_dir.name / RESULT).write_text(json.dumps(out, indent=1))
        print(case_dir.name, run.get("count", run["status"]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
