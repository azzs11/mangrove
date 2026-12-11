"""Figures follow decision 007: its palette values, and ramps that read in the right direction."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pytest

from mangrove.plot.conformance import conformance_chart
from mangrove.plot.palette import DARK, LIGHT, Mode, oklab_lightness

RECORD = Path(__file__).resolve().parents[1] / "docs" / "decisions" / "007-visual-design.md"


def _row(name: str) -> str:
    return next(line for line in RECORD.read_text().splitlines() if line.startswith(f"| {name}"))


def test_palette_matches_decision_record() -> None:
    # The record and the code must not drift apart: every hex in the record's rows is here.
    layers = re.findall(r"#[0-9a-f]{6}", _row("Layers 1, 2, 3"))
    assert tuple(layers) == (*LIGHT.layers, *DARK.layers)
    classes = re.findall(r"#[0-9a-f]{6}", _row("Conformance classes"))
    assert tuple(classes) == (*LIGHT.classes, *DARK.classes)
    diverging = re.findall(r"#[0-9a-f]{6}", _row("Diverging output fill"))
    assert tuple(diverging) == (*LIGHT.diverging, *DARK.diverging)


@pytest.mark.parametrize("mode", [LIGHT, DARK])
def test_diverging_arms_run_towards_the_midpoint(mode: Mode) -> None:
    # In light mode both poles are darker than the grey midpoint; in dark mode both are lighter.
    neg, mid, pos = (oklab_lightness(c) for c in mode.diverging)
    if mode is LIGHT:
        assert neg < mid
        assert pos < mid
    else:
        assert neg > mid
        assert pos > mid


def test_oklab_lightness_of_black_and_white() -> None:
    assert oklab_lightness("#000000") == pytest.approx(0.0, abs=1e-9)
    assert oklab_lightness("#ffffff") == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("mode", [LIGHT, DARK])
def test_conformance_chart_labels_every_wide_segment(mode: Mode) -> None:
    rows = [
        ("A", Counter({"agree": 60, "G": 5, "U": 1})),
        ("B", Counter({"agree": 50, "F": 16})),
    ]
    fig = conformance_chart(rows, mode, caption="test")
    ax = fig.axes[0]
    labels = sorted(t.get_text() for t in ax.texts)
    # 1 of 66 is under 4% of the axis, so it is left to the legend and the table.
    assert labels == sorted(["60", "5", "50", "16"])
    assert len(ax.patches) == 5  # one bar per non-empty segment
