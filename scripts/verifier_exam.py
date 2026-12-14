"""Hard exams for verifiers (extension E4), as docs/study/verifiers.md says.

    python scripts/verifier_exam.py build            # write the exam: ONNX, VNN-LIB, truth
    python scripts/verifier_exam.py grade <tool>     # mark results/<tool>/*.json against the truth
    python scripts/verifier_exam.py table            # the results page's tables, from the reports

Output: runs/study/<commit>/exam/{onnx/, vnnlib/, networks/, certificates/, instances.csv,
truth.json, report-<tool>.json}. Each box has a certificate of its exact maximum, confirmed by
checker/check_maximum.py during the build, so the truth of every question can be rechecked.
An adapter writes one ``results/<tool>/<instance>.json`` per question:
``{"answer": "holds" | "violated" | "unknown", "point": ["p/q", ...] | null, "seconds": s}``.
"""

from __future__ import annotations

import importlib
import json
import os
import random
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import torch
from study_common import ROOT, SAFETY_SECONDS, study_dir, write_json
from study_global import split

from mangrove.certificate import certify_maximum
from mangrove.exact import parse_fraction
from mangrove.exam import (
    Answer,
    Question,
    box_maximum,
    float32,
    grade,
    onnx_model,
    question,
    read_point,
    vnnlib,
    wrong_because,
)
from mangrove.io import Provenance, dumps, loads
from mangrove.network import ExactMLP
from mangrove.training import build_mlp, train

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "checker"))
checker: Any = importlib.import_module("check_maximum")  # the standalone checker, stdlib only

STEPS, LEARNING_RATE, MAX_REGIONS = 3000, 1e-2, 20_000  # as the global study
NETWORKS = [
    (data, n, width, depth)
    for data, n, widths in (
        ("moons", 2, (8, 16, 32)),
        ("circles", 2, (8, 16, 32)),
        ("banknote", 4, (8, 16)),
    )
    for width in widths
    for depth in (1, 2, 3)
]
RADII = (Fraction(1, 20), Fraction(1, 5))
EXPONENTS = (4, 10, 16, 20, 24, 30, 40)
TIMEOUT = 60
SAMPLES = 10_000


KINDS = ("correct", "wrong verdict", "bad point", "no answer")


def text(q: Fraction) -> str:
    return f"{q.numerator}/{q.denominator}"


def trained(data: str, n: int, width: int, depth: int) -> tuple[ExactMLP, Any]:
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    x_tr, x_te, y_tr, _ = split(data, 0)
    torch.manual_seed(0)  # seed 0, as scripts/study_global.py
    model = train(build_mlp(n, width, depth), x_tr, y_tr, steps=STEPS, learning_rate=LEARNING_RATE)
    return ExactMLP.from_torch(model), x_te


def build() -> int:
    import onnxruntime as ort  # noqa: PLC0415 (only the build checks files)

    out = study_dir() / "exam"
    (out / "onnx").mkdir(parents=True, exist_ok=True)
    for folder in ("vnnlib", "networks", "certificates"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    truth: dict[str, Any] = {}
    rows = []
    for data, n, width, depth in NETWORKS:
        name = f"{data}-d{depth}-w{width}"
        net, x_te = trained(data, n, width, depth)
        model = onnx_model(net)
        (out / "onnx" / f"{name}.onnx").write_bytes(model)
        network_doc = dumps(net, Provenance(source=f"verifier exam, {data}, seed 0, {STEPS} steps"))
        (out / "networks" / f"{name}.json").write_text(network_doc)
        session = ort.InferenceSession(model)
        for p, centre in enumerate(x_te[:2]):
            for radius in RADII:
                lower = [float32(Fraction(float(c)) - radius) for c in centre]
                upper = [float32(Fraction(float(c)) + radius) for c in centre]
                box = f"{name}-p{p}-r{radius.denominator}"
                m = box_maximum(
                    net, lower, upper, max_regions=MAX_REGIONS, time_limit=SAFETY_SECONDS
                )
                check_maximum(net, m, session, random.Random(box))
                # The truth of every "holds" question rests on this certificate; the standalone
                # checker confirms it here, and anyone can rerun it.
                cert = certify_maximum(net, lower, upper)
                confirmed = checker.check(json.loads(network_doc), json.loads(json.dumps(cert)))
                if confirmed != m.value:
                    raise AssertionError(f"{box}: the certificate does not confirm the maximum")
                (out / "certificates" / f"{box}.json").write_text(json.dumps(cert))
                for k in EXPONENTS:
                    for holds in (True, False):
                        q = question(m, Fraction(1, 2**k), holds=holds)
                        instance = f"{box}-k{k}-{q.truth}"
                        (out / "vnnlib" / f"{instance}.vnnlib").write_text(vnnlib(q))
                        rows.append(f"onnx/{name}.onnx,vnnlib/{instance}.vnnlib,{TIMEOUT}")
                        truth[instance] = {
                            "network": name,
                            "truth": q.truth,
                            "threshold": text(q.threshold),
                            "lower": [text(v) for v in q.lower],
                            "upper": [text(v) for v in q.upper],
                            "maximum": text(m.value),
                            "point": [text(v) for v in m.point],
                            "regions": m.regions,
                            "k": k,
                        }
        print(name, flush=True)
    (out / "instances.csv").write_text("\n".join(rows) + "\n")
    write_json(out / "truth.json", truth)
    print(f"{len(truth)} questions")
    return 0


def check_maximum(net: ExactMLP, m: Any, session: Any, rng: random.Random) -> None:
    """The protocol's checks: no sample beats M, and the ONNX file agrees at the maximiser."""
    for _ in range(SAMPLES):
        t = [Fraction(rng.randint(0, 2**20), 2**20) for _ in m.lower]
        x = [lo + (hi - lo) * ti for lo, hi, ti in zip(m.lower, m.upper, t, strict=True)]
        if net(x)[0] > m.value:
            raise AssertionError(f"a sample beats the maximum at {x}")
    (y,) = session.run(None, {"X": np.array([[float(v) for v in m.point]], dtype=np.float32)})
    if abs(float(y[0, 0]) - float(m.value)) > 1e-3 * max(1.0, abs(float(m.value))):
        raise AssertionError("the ONNX file disagrees with the network at the maximiser")


def mark(tool: str) -> int:
    out = study_dir() / "exam"
    truth = json.loads((out / "truth.json").read_text())
    nets: dict[str, ExactMLP] = {}
    marks: list[tuple[int, str, str]] = []
    wrong: list[dict[str, Any]] = []
    as_input_only = 0
    for instance, t in truth.items():
        path = out / "results" / tool / f"{instance}.json"
        result: dict[str, Any] = json.loads(path.read_text()) if path.is_file() else {}
        answers: dict[str, Answer] = {"holds": "holds", "violated": "violated"}
        answer = answers.get(result.get("answer", ""), "unknown")
        name = t["network"]
        if name not in nets:
            nets[name] = loads((out / "networks" / f"{name}.json").read_text())[0]
        net = nets[name]
        q = Question(
            tuple(map(parse_fraction, t["lower"])),
            tuple(map(parse_fraction, t["upper"])),
            parse_fraction(t["threshold"]),
            t["truth"],
            Fraction(1, 2 ** t["k"]),
        )
        printed = [parse_fraction(v) for v in result["point"]] if result.get("point") else None
        # A claim stands if the point as given is a counterexample, or the network input it names
        # is. Tools that search in float64 need the first reading, tools that print a float32 in
        # decimals the second.
        given = grade(net, q, answer, printed)
        point = read_point(printed) if printed and given == "wrong" else printed
        verdict = grade(net, q, answer, point)
        # A wrong answer is either a wrong verdict, or the right verdict ("violated") with a point
        # that is not a counterexample; the protocol reports the two apart.
        kind = (
            verdict
            if verdict != "wrong"
            else ("bad point" if answer == t["truth"] else "wrong verdict")
        )
        marks.append((t["k"], t["truth"], kind))
        as_input_only += verdict == "correct" and given == "wrong"
        if verdict == "wrong":
            wrong.append(
                {
                    "instance": instance,
                    "kind": kind,
                    **t,
                    "answer": result["answer"],
                    "claimed_point": result.get("point"),
                    "why": wrong_because(net, q, answer, point),
                }
            )
    table = Counter(marks)
    by_margin = [
        {"k": k, "truth": side, **{v: table[(k, side, v)] for v in KINDS}}
        for k in EXPONENTS
        for side in ("holds", "violated")
    ]
    report = {
        "tool": tool,
        "graded_by": os.environ.get("MANGROVE_CODE", "unknown"),
        "questions": len(marks),
        "counterexample_only_as_float32": as_input_only,
        "by_margin": by_margin,
        "wrong": wrong,
    }
    write_json(out / f"report-{tool}.json", report)
    for row in by_margin:
        print(row)
    verdicts = sum(w["kind"] == "wrong verdict" for w in wrong)
    print(f"{verdicts} wrong verdicts, {len(wrong) - verdicts} right verdicts with a bad point")
    print(f"{as_input_only} points are counterexamples only when read as float32 inputs")
    return 0


def tables() -> int:
    """Markdown tables from the published reports, so no number on the page is typed by hand."""
    for path in sorted((ROOT / "docs" / "research" / "exam").glob("report-*.json")):
        report = json.loads(path.read_text())
        print(f"\n{report['tool']}, graded by {report['graded_by'][:7]}\n")
        print("| Margin | Right | Wrong verdict | Right verdict, bad point | No answer |")
        print("|---|---|---|---|---|")
        for k in EXPONENTS:
            rows = [r for r in report["by_margin"] if r["k"] == k]
            print(f"| 2^-{k} | " + " | ".join(str(sum(r[v] for r in rows)) for v in KINDS) + " |")
        wrong = [w for w in report["wrong"] if w["kind"] == "wrong verdict"]
        # |tau - M| in units of 2^-23 |M|, about one step between neighbouring float32 outputs.
        steps = [abs(Fraction(w["threshold"]) / Fraction(w["maximum"]) - 1) * 2**23 for w in wrong]
        print(f"\n{len(wrong)} wrong verdicts; margins in float32 steps of the output:")
        print(f"largest {float(max(steps)):.3g}, above one step {sum(s > 1 for s in steps)}")
    return 0


def main() -> int:
    if sys.argv[1:2] == ["build"]:
        return build()
    if sys.argv[1:2] == ["grade"] and len(sys.argv[2:]) == 1:
        return mark(sys.argv[2])
    if sys.argv[1:2] == ["table"]:
        return tables()
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
