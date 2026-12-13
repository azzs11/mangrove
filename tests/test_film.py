"""The browser's films (``docs/javascripts/film-core.mjs``) against `mangrove.kinetics`."""

import json
from pathlib import Path
from typing import Any

import pytest

from mangrove.io import loads
from mangrove.kinetics import region_events
from mangrove.network import Pattern

CASES = json.loads((Path(__file__).parent / "fixtures" / "film.json").read_text(encoding="utf-8"))


def spell(patterns: frozenset[Pattern]) -> list[str]:
    return sorted("|".join("".join(str(int(b)) for b in layer) for layer in p) for p in patterns)


@pytest.mark.parametrize(
    "case", CASES, ids=lambda c: f"{c['data']}-d{c['depth']}-{c['from']}-{c['to']}"
)
def test_browser_film_equals_the_reference(case: dict[str, Any]) -> None:
    a, b = (loads(json.dumps(n))[0] for n in case["networks"])
    events = region_events(a, b).events
    assert [(spell(e.born), spell(e.died)) for e in events] == [
        (e["born"], e["died"]) for e in case["events"]
    ]
    # Each side encloses the moment in an interval of its own, at most 2^-24 long.
    for ours, theirs in zip(events, case["events"], strict=True):
        assert abs(float(ours.after) - theirs["t"]) <= 2**-23
