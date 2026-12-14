"""The browser lab's counts against the exact oracle.

``tests/fixtures/lab.json`` holds networks trained and counted by ``docs/javascripts/lab-core.mjs``.
Coarse weight grids are included because they produce zero weights and concurrent creases.
"""

import json
import re
from pathlib import Path
from typing import Any

import pytest

from mangrove.io import loads
from mangrove.regions import Domain, count_regions

ROOT = Path(__file__).resolve().parents[1]
CASES = json.loads((Path(__file__).parent / "fixtures" / "lab.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", CASES, ids=lambda c: f"{c['data']}-{c['seed']}-b{c['bits']}")
def test_browser_counts_equal_the_oracle(case: dict[str, Any]) -> None:
    net, _ = loads(json.dumps(case["network"]))
    counts = count_regions(net, Domain.box(2), lower_dimensional=False)
    assert (counts.r2, counts.r4, counts.r6) == (case["r2"], case["r4"], case["r6"])


def test_fixture_separates_the_definitions() -> None:
    assert sum(c["r4"] < c["r2"] for c in CASES) >= 5


def test_documented_examples_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "network.json").write_text(json.dumps(CASES[0]["network"]), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    for page in ("guide/start.md", "lab/index.md", "concepts/certificates.md"):
        text = (ROOT / "docs" / page).read_text(encoding="utf-8")
        # Later blocks of a page may use what earlier ones defined, as a reader would.
        block = "\n".join(re.findall(r"```python\n(.*?)```", text, re.DOTALL))
        exec(compile(block, page, "exec"), {})
    assert "activation regions" in capsys.readouterr().out
