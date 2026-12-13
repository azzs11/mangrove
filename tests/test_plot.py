"""Figures follow decision 007: its palette values, and ramps that read in the right direction."""

from __future__ import annotations

import json
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from _reference import seeded_torch_mlp
from mangrove.network import ExactMLP
from mangrove.plot.conformance import conformance_chart
from mangrove.plot.explorer import colour_stops, explorer_html
from mangrove.plot.palette import DARK, LIGHT, Mode, oklab_lightness
from mangrove.plot.regions import phantom_audit, region_figure, region_geometry
from mangrove.plot.study import Panel, Series, line_panels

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
    surfaces = re.findall(r"#[0-9a-f]{6}", _row("Surfaces and inks"))
    light = (LIGHT.surface, LIGHT.ink, LIGHT.ink_secondary, LIGHT.hairline, LIGHT.baseline)
    dark = (DARK.surface, DARK.ink, DARK.ink_secondary, DARK.hairline, DARK.baseline)
    assert tuple(surfaces) == (*light, *dark)
    assert re.findall(r"#[0-9a-f]{6}", _row('"agree"')) == [LIGHT.agree, DARK.agree]
    for token in ("Accent |", "Accent text", "Tint", "Card"):
        values = re.findall(r"#[0-9a-f]{6}", _row(token))
        name = token.rstrip(" |").lower().replace(" ", "_")
        assert values == [getattr(LIGHT, name), getattr(DARK, name)]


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


# A network whose second hidden neuron feeds nothing: f(x) = relu(x1) - 1/2. Its activation
# boundary x2 = 0 changes the pattern but not the function, so it must be drawn as a phantom.
def _phantom_net() -> ExactMLP:
    return ExactMLP.from_float_parameters([[[1, 0], [0, 1]], [[1, 0]]], [[0, 0], [-0.5]])


def _area(polygon: tuple[tuple[Fraction, Fraction], ...]) -> Fraction:
    # Shoelace formula, exact; positive for counter-clockwise order.
    pairs = zip(polygon, polygon[1:] + polygon[:1], strict=True)
    return sum((p[0] * q[1] - q[0] * p[1] for p, q in pairs), Fraction(0)) / 2


def test_phantom_edges_are_activation_changes_that_keep_the_map() -> None:
    g = region_geometry(_phantom_net())
    assert (g.activation_regions, g.pieces) == (4, 2)
    kinds = sorted((e.kind, tuple(sorted((float(e.p[0]), float(e.q[0]))))) for e in g.edges)
    # x1 = 0 (two segments) is a crease; x2 = 0 (two segments) is a phantom.
    assert kinds == [
        ("crease", (0.0, 0.0)),
        ("crease", (0.0, 0.0)),
        ("phantom", (-1.0, 0.0)),
        ("phantom", (0.0, 1.0)),
    ]
    # f = 0 on x1 = 1/2, crossing the two regions with x1 > 0.
    ends = sorted(sorted(seg) for seg in g.boundary)
    half = Fraction(1, 2)
    assert ends == [
        [(half, Fraction(-1)), (half, Fraction(0))],
        [(half, Fraction(0)), (half, Fraction(1))],
    ]


@pytest.mark.parametrize("seed", range(4))
def test_region_polygons_tile_the_square(seed: int) -> None:
    net = ExactMLP.from_torch(seeded_torch_mlp((2, 6, 5, 1), seed))
    g = region_geometry(net, Fraction(2))
    assert all(len(p) >= 3 for p in g.polygons)
    assert all(_area(p) > 0 for p in g.polygons)  # counter-clockwise and non-degenerate
    assert sum(_area(p) for p in g.polygons) == Fraction(4) ** 2
    # Definition 4 merges neighbours with one map, which is exactly what a phantom edge joins.
    has_phantom = any(e.kind == "phantom" for e in g.edges)
    assert has_phantom == (g.pieces < g.activation_regions)


@pytest.mark.parametrize("mode", [LIGHT, DARK])
def test_region_figure_states_both_counts(mode: Mode) -> None:
    net = _phantom_net()
    fig = region_figure(net, region_geometry(net), mode, caption="test", pixels=32)
    text = " ".join(t.get_text() for t in fig.texts)
    assert "4 activation regions (Def. 2), 2 pieces (Def. 4)" in text
    box = fig.axes[0].get_legend()
    assert box is not None
    legend = [t.get_text() for t in box.get_texts()]
    assert legend[1].endswith("(2)")
    assert legend[2].endswith("(2)")


# Seeds whose network has phantom edges on [-3, 3]^2 (seeds 0, 1 and 4 have none).
@pytest.mark.parametrize("seed", [2, 3, 5])
def test_phantoms_of_dense_generic_networks_lie_in_dead_plateaus(seed: int) -> None:
    # Narrow layers make a fully inactive layer, and so phantom edges, likely; the audit must
    # then find the output flat and a later layer dead on both sides of every one.
    net = ExactMLP.from_torch(seeded_torch_mlp((2, 3, 3, 3, 1), seed))
    audit = phantom_audit(region_geometry(net, Fraction(3)))
    assert audit.sides > 0
    assert audit.flat == audit.sides
    assert audit.dead_layer == audit.sides


def test_phantom_from_a_zero_weight_is_not_a_dead_layer() -> None:
    # The phantom net mutes neuron 2 with a zero output weight: exact cancellation, no dead
    # layer, and f is not flat on the side where x1 > 0.
    audit = phantom_audit(region_geometry(_phantom_net()))
    assert audit.sides == 4
    assert audit.dead_layer == 0
    assert audit.flat == 2


def test_gradient_stops_reproduce_the_diverging_scale() -> None:
    bound = Fraction(4)
    # Crossing zero: a middle stop at f = 0, a quarter of the way from -1 to 3.
    stops = colour_stops(Fraction(-1), Fraction(3), bound, LIGHT)
    assert [o for o, _ in stops] == [Fraction(0), Fraction(1, 4), Fraction(1)]
    assert stops[1][1] == LIGHT.diverging[1]
    # The extremes of the scale are the palette's poles.
    assert colour_stops(-bound, bound, bound, LIGHT)[0][1] == LIGHT.diverging[0]
    assert colour_stops(-bound, bound, bound, LIGHT)[-1][1] == LIGHT.diverging[2]
    # One sign: no middle stop.
    assert len(colour_stops(Fraction(1), Fraction(2), bound, DARK)) == 2


def test_explorer_is_self_contained_and_lists_every_region() -> None:
    net = ExactMLP.from_torch(seeded_torch_mlp((2, 3, 3, 3, 1), 3))
    g = region_geometry(net, Fraction(3))
    page = explorer_html(g, title="t", caption="c")
    # One path per region in each of the light and dark plots, and no external resource.
    assert page.count('class="region"') == 2 * g.activation_regions
    assert "src=" not in page
    assert "href=" not in page
    assert re.findall(r"https?://", page) == []
    data = json.loads(re.search(r'id="data">(.*?)</script>', page, re.S).group(1))  # type: ignore[union-attr]
    assert len(data["regions"]) == g.activation_regions
    assert len({r["piece"] for r in data["regions"]}) == g.pieces


def test_study_panels_place_step_zero_left_of_the_log_axis() -> None:
    steps = [0, 1, 10, 100]
    series = Series("E1", 1, steps, [3.0, 2.0, 1.0, 2.0], [2.5] * 4, [3.5] * 4, dashed=True)
    fig = line_panels(
        [Panel("Training points", "cuts", (series,))],
        LIGHT,
        title="t",
        xlabel="step",
        caption="c",
        columns=1,
        steps=True,
    )
    (ax,) = fig.axes
    x = ax.lines[0].get_xdata()
    assert 0 < float(np.asarray(x)[0]) < 1
    assert ax.lines[0].get_color() == LIGHT.layers[1]
    assert not fig.legends  # one series needs no legend
    plt.close(fig)
