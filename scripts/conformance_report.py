"""Compare every tool result in runs/conformance/<commit>/out with the oracle.

Writes report.json (one finding per case, tool and mode) and report.md (summary and every
disagreement) next to the suite. A case a tool should have run but has no result for is a
failure (F), so a crashed or stopped run is never silently dropped.

With a folder as argument it only redraws the charts from the report.json there.
"""

from __future__ import annotations

import json
import os
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt

from mangrove.conformance.compare import (
    Finding,
    compare_canonicalpoly,
    compare_parx,
    compare_polypart,
    compare_splinecam,
    compare_tropicalnn,
)
from mangrove.conformance.suite import Case, iter_suite
from mangrove.plot.conformance import OUTCOMES, conformance_chart
from mangrove.plot.palette import DARK, LIGHT

ROOT = Path(__file__).resolve().parents[1]
# (tool, result file stem, modes in that file). A variant run on no case at all is left out of
# the report; one run on some cases counts a missing result as a failure.
RESULTS = (
    ("tropicalnn", "tropicalnn", ("oscar", "highs")),
    ("splinecam", "splinecam", ("float64",)),
    ("canonicalpoly", "canonicalpoly", ("float32",)),
    ("canonicalpoly", "canonicalpoly-fixed", ("float32-fixed",)),
    ("polypart", "polypart", ("exact",)),
    ("parx", "parx", ("float64",)),
)
LABELS = {
    ("tropicalnn", "oscar"): "TropicalNN.jl, exact",
    ("tropicalnn", "highs"): "TropicalNN.jl, HiGHS",
    ("splinecam", "float64"): "SplineCam",
    ("canonicalpoly", "float32"): "canonicalpoly",
    ("canonicalpoly", "float32-fixed"): "canonicalpoly, fixed",
    ("polypart", "exact"): "polypart, one layer",
    ("parx", "float64"): "parx",
}
COMPARE = {
    "tropicalnn": compare_tropicalnn,
    "splinecam": compare_splinecam,
    "canonicalpoly": compare_canonicalpoly,
    "polypart": compare_polypart,
    "parx": compare_parx,
}


def applies(tool: str, case: Case) -> bool:
    """polypart partitions by one hyperplane arrangement, so it covers one hidden layer only;
    parx takes any depth and dimension."""
    if tool == "polypart":
        return len(case.network.hidden_widths) == 1
    if tool == "parx":
        return True
    return tool in case.tools


def draw(folder: Path, commit: str, findings: list[Finding]) -> None:
    """Write report-light.svg and report-dark.svg."""
    present = {(f.tool, f.mode) for f in findings}
    rows = [
        (label, Counter[str](f.outcome for f in findings if (f.tool, f.mode) == key))
        for key, label in LABELS.items()
        if key in present
    ]
    caption = f"{len({f.case for f in findings})} cases; suite and oracle at {commit[:12]}"
    # A fixed hash salt and no date keep each SVG byte-identical between runs of the same data.
    plt.rcParams["svg.hashsalt"] = "mangrove"
    for name, palette in (("light", LIGHT), ("dark", DARK)):
        fig = conformance_chart(rows, palette, caption=caption)
        fig.savefig(folder / f"report-{name}.svg", metadata={"Date": None})
        plt.close(fig)


def redraw(folder: Path) -> int:
    """The charts again from a saved report.json, without computing anything."""
    saved = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    draw(folder, saved["commit"], [Finding(**f) for f in saved["findings"]])
    return 0


def main() -> int:
    if len(sys.argv) > 1:
        return redraw(Path(sys.argv[1]))
    commit = os.environ.get("MANGROVE_COMMIT", "unknown")
    base = ROOT / "runs" / "conformance" / commit
    suite, out = base / "suite", base / "out"
    if not suite.is_dir():
        print(f"no suite at {suite.relative_to(ROOT)}", file=sys.stderr)
        return 1
    cases = list(iter_suite(suite))
    results = [r for r in RESULTS if any((out / c.name / f"{r[1]}.json").is_file() for c in cases)]
    findings: list[Finding] = []
    for case in cases:
        for tool, stem, modes in results:
            if not applies(tool, case):
                continue
            path = out / case.name / f"{stem}.json"
            if not path.is_file():
                findings += [
                    Finding(case.name, case.kind, tool, m, "F", None, None, "no result")
                    for m in modes
                ]
                continue
            findings += COMPARE[tool](case, path)
            print(case.name, [f.outcome for f in findings[-len(modes) :]], flush=True)

    (base / "report.json").write_text(
        json.dumps({"commit": commit, "findings": [f.to_json() for f in findings]}, indent=1)
        + "\n",
        encoding="utf-8",
    )
    lines = [
        "# Conformance report",
        "",
        f"Suite and oracle at commit `{commit}`. Classes: agree; D definition; G genericity;",
        "N numerical; F failure; E proven error; U unexplained;",
        "oracle-limit (the oracle hit its time limit).",
        "",
        "| Tool | Mode | Kind | " + " | ".join(OUTCOMES) + " |",
        "|---|---|---|" + "---|" * len(OUTCOMES),
    ]
    groups: Counter[tuple[str, ...]] = Counter(
        (f.tool, f.mode, f.kind, f.outcome) for f in findings
    )
    for tool, _, modes in results:
        for mode in modes:
            for kind in ("hand", "random", "trained"):
                row = [str(groups[(tool, mode, kind, o)]) for o in OUTCOMES]
                lines.append(f"| {tool} | {mode} | {kind} | " + " | ".join(row) + " |")
    lines += ["", "## Disagreements", ""]
    lines += [
        f"- `{f.case}` {f.tool}/{f.mode}: **{f.outcome}**, tool {f.tool_count}, "
        f"oracle {f.oracle_count}. {f.detail}"
        for f in findings
        if f.outcome != "agree"
    ] or ["None."]
    lines[6:6] = ["![Outcome per case](report-light.svg)", ""]
    (base / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    draw(base, commit, findings)
    print((base / "report.md").relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
