"""Sit the verifier exam with Marabou.

Input:  /exam/instances.csv, /exam/onnx/*.onnx, /exam/vnnlib/*.vnnlib   (read-only)
Output: /out/<instance>.json  {"answer", "point", "raw", "seconds"}

Each question runs in its own process (solve.py) with Marabou's own timeout, and is killed after
a grace period. Marabou says ``unsat`` (the property holds), ``sat`` with an input (violated), or
something else (no answer). The input values are float64 and read exactly; the grader decides in
exact arithmetic whether they form a counterexample.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

EXAM, OUT = Path("/exam"), Path("/out")
GRACE = 30


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for line in (EXAM / "instances.csv").read_text().splitlines():
        onnx, vnnlib, timeout = line.split(",")
        instance = Path(vnnlib).stem
        target = OUT / f"{instance}.json"
        if target.is_file():
            continue
        start = time.perf_counter()
        command = [
            sys.executable,
            "/opt/adapter/solve.py",
            str(EXAM / onnx),
            str(EXAM / vnnlib),
            timeout,
        ]
        try:
            run = subprocess.run(
                command, capture_output=True, text=True, check=False, timeout=float(timeout) + GRACE
            )
            lines = run.stdout.strip().splitlines()
            raw, tail = (lines[-1] if lines else ""), run.stderr[-2000:]
        except subprocess.TimeoutExpired:
            raw, tail = "", "killed after the grace period"
        try:
            result = json.loads(raw)
        except json.JSONDecodeError:
            result = {"code": "crash", "point": None}
        answer = {"unsat": "holds", "sat": "violated"}.get(result["code"], "unknown")
        point = None
        if answer == "violated" and result["point"]:
            exact = [Fraction(float(v)) for v in result["point"]]
            point = [f"{q.numerator}/{q.denominator}" for q in exact]
        doc = {
            "answer": answer,
            "point": point,
            "raw": raw[:4000],
            "stderr_tail": tail if answer == "unknown" else "",
            "seconds": time.perf_counter() - start,
        }
        target.write_text(json.dumps(doc, indent=1) + "\n")
        print(instance, answer, flush=True)


if __name__ == "__main__":
    main()
