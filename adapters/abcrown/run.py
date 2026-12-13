"""Sit the verifier exam with α,β-CROWN.

Input:  /exam/instances.csv, /exam/onnx/*.onnx, /exam/vnnlib/*.vnnlib   (read-only)
Output: /out/<instance>.json  {"answer", "point", "raw", "seconds"}

Each question runs in its own process, as in VNN-COMP's run_instance.sh, with the tool's
``--timeout``. The results file starts with ``unsat`` (property holds), ``sat`` (violated) or
``timeout``; after ``sat`` it holds the counterexample as ``(X_i value)`` pairs. Values are read
as exact decimals: the grader decides in exact arithmetic whether the point is a counterexample.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from fractions import Fraction
from pathlib import Path

EXAM, OUT = Path("/exam"), Path("/out")
ABCROWN = "/opt/abcrown/complete_verifier/abcrown.py"
GRACE = 30  # seconds past the tool's own timeout before the process is killed
PAIR = re.compile(r"\(\s*X_(\d+)\s+([-+0-9.eE]+)\s*\)")


def parse(text: str) -> tuple[str, list[str] | None]:
    lines = text.strip().splitlines()
    word = lines[0].strip() if lines else ""
    answer = {"unsat": "holds", "sat": "violated"}.get(word, "unknown")
    if answer != "violated":
        return answer, None
    pairs = sorted((int(i), v) for i, v in PAIR.findall(text))
    if not pairs or [i for i, _ in pairs] != list(range(len(pairs))):
        return answer, None  # no readable point: graded as a wrong "violated"
    point = [Fraction(v) for _, v in pairs]
    return answer, [f"{q.numerator}/{q.denominator}" for q in point]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for line in (EXAM / "instances.csv").read_text().splitlines():
        onnx, vnnlib, timeout = line.split(",")
        instance = Path(vnnlib).stem
        target = OUT / f"{instance}.json"
        if target.is_file():
            continue
        start = time.perf_counter()
        with tempfile.TemporaryDirectory() as tmp:
            results = Path(tmp) / "out.txt"
            # The tool writes a compiled copy beside the VNN-LIB file; the exam stays read-only.
            local_onnx, local_vnnlib = Path(tmp) / "net.onnx", Path(tmp) / "spec.vnnlib"
            shutil.copyfile(EXAM / onnx, local_onnx)
            shutil.copyfile(EXAM / vnnlib, local_vnnlib)
            command = [
                "python", ABCROWN, "--config", "/opt/adapter/config.yaml",
                "--onnx_path", str(local_onnx), "--vnnlib_path", str(local_vnnlib),
                "--results_file", str(results), "--timeout", timeout,
            ]  # fmt: skip
            try:
                run = subprocess.run(
                    command, cwd=tmp, capture_output=True, text=True, check=False,
                    timeout=float(timeout) + GRACE, env={**os.environ, "HOME": tmp},
                )  # fmt: skip
                raw = results.read_text() if results.is_file() else ""
                tail = run.stderr[-2000:] if not raw else ""
            except subprocess.TimeoutExpired:
                raw, tail = "", "killed after the grace period"
        answer, point = parse(raw)
        doc = {
            "answer": answer,
            "point": point,
            "raw": raw[:4000],
            "stderr_tail": tail,
            "seconds": time.perf_counter() - start,
        }
        target.write_text(json.dumps(doc, indent=1) + "\n")
        print(instance, answer, flush=True)


if __name__ == "__main__":
    main()
