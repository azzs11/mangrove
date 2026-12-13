"""The conformance suite format and the classification of tool results.

Tool results are built from the oracle itself and then perturbed one way at a time, so each
class is reached by a known cause.
"""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

from _reference import seeded_torch_mlp
from mangrove import examples, io
from mangrove.conformance.compare import (
    compare_canonicalpoly,
    compare_parx,
    compare_polypart,
    compare_splinecam,
    compare_tropicalnn,
)
from mangrove.conformance.suite import TOOLS, Case, Slice, iter_suite, write_case
from mangrove.exact import QMatrix, fraction_to_string
from mangrove.network import ExactMLP, Layer
from mangrove.regions import Domain, complex_vertices, enumerate_regions, function_pieces

F = Fraction
IDENTITY = QMatrix([[F(1), F(0)], [F(0), F(1)]])


def make_case(net: ExactMLP, kind: str = "random") -> Case:
    return Case(
        name="case",
        kind=kind,  # type: ignore[arg-type]
        network=net,
        provenance=io.Provenance(source="test"),
        tools=TOOLS,
        slice=Slice((F(0), F(0)), IDENTITY, F(2)),
    )


def tropicalnn_result(net: ExactMLP, drop: int = 0, count: int | None = None) -> dict[str, Any]:
    pieces = function_pieces(
        enumerate_regions(net, Domain.whole_space(net.input_dim), lower_dimensional=False)
    ).open_connected
    regions = [
        {
            "cells": len(p.regions),
            "matrix": [[fraction_to_string(v) for v in row] for row in p.affine_map[0]],
            "offset": [fraction_to_string(v) for v in p.affine_map[1]],
        }
        for p in pieces[drop:]
    ]
    run = {
        "status": "ok",
        "count": len(regions) if count is None else count,
        "regions": regions,
        "seconds": 0.0,
    }
    return {"runs": [{"mode": "oscar", **run}]}


def write(tmp_path: Path, result: dict[str, Any]) -> Path:
    path = tmp_path / "result.json"
    path.write_text(json.dumps(result))
    return path


def test_suite_round_trip(tmp_path: Path) -> None:
    net = examples.two_cones()
    case = make_case(net, "hand")
    write_case(tmp_path, case)
    (back,) = iter_suite(tmp_path)
    assert back.network.layers == net.layers
    assert back.slice == case.slice
    assert back.tools == TOOLS


@pytest.mark.parametrize("seed", range(3))
def test_tropicalnn_agreement(tmp_path: Path, seed: int) -> None:
    net = ExactMLP.from_torch(seeded_torch_mlp((2, 5, 3, 1), seed))
    (finding,) = compare_tropicalnn(make_case(net), write(tmp_path, tropicalnn_result(net)))
    assert finding.outcome == "agree"


def test_tropicalnn_missing_piece_is_unexplained(tmp_path: Path) -> None:
    net = ExactMLP.from_torch(seeded_torch_mlp((2, 5, 3, 1), 0))
    (finding,) = compare_tropicalnn(make_case(net), write(tmp_path, tropicalnn_result(net, 1)))
    assert finding.outcome == "U"


def test_tropicalnn_missing_piece_on_degenerate_case_is_genericity(tmp_path: Path) -> None:
    net = examples.concurrent_lines()
    result = tropicalnn_result(net, drop=1)
    (finding,) = compare_tropicalnn(make_case(net, "hand"), write(tmp_path, result))
    assert finding.outcome == "G"


def test_tropicalnn_counting_closed_pieces_is_a_definition_difference(tmp_path: Path) -> None:
    # Two cones: R4 = 6, R5 = 5. A tool reporting 5 pieces counts Definition 5.
    net = examples.two_cones()
    result = tropicalnn_result(net, drop=1, count=5)
    (finding,) = compare_tropicalnn(make_case(net, "random"), write(tmp_path, result))
    assert finding.outcome == "D"


def splinecam_result(case: Case, drop: int = 0, duplicate: bool = False) -> dict[str, Any]:
    local = case.slice.network_on_slice(case.network)
    full = enumerate_regions(local, case.slice.domain(), lower_dimensional=False).full_dimensional
    d = case.slice.directions.rows()
    regions = []
    for r in full[drop:]:
        t = r.witness[:2]
        x = [
            o + sum((di * ti for di, ti in zip(row, t, strict=True)), F(0))
            for o, row in zip(case.slice.origin, d, strict=True)
        ]
        regions.append({"mean": [float(v) for v in x], "area": 0.1, "vertices": 4})
    if duplicate:
        regions.append(dict(regions[0]))
    run = {
        "mode": "float64",
        "status": "ok",
        "count": len(regions),
        "regions": regions,
        "seconds": 0.0,
    }
    return {"runs": [run]}


@pytest.mark.parametrize("seed", range(3))
def test_splinecam_agreement(tmp_path: Path, seed: int) -> None:
    case = make_case(ExactMLP.from_torch(seeded_torch_mlp((2, 6, 4, 1), seed)))
    (finding,) = compare_splinecam(case, write(tmp_path, splinecam_result(case)))
    assert finding.outcome == "agree"


def test_splinecam_missed_and_split_regions(tmp_path: Path) -> None:
    case = make_case(ExactMLP.from_torch(seeded_torch_mlp((2, 6, 4, 1), 0)))
    (missed,) = compare_splinecam(case, write(tmp_path, splinecam_result(case, drop=1)))
    assert missed.outcome == "U"
    assert "missed 1" in missed.detail
    (split,) = compare_splinecam(case, write(tmp_path, splinecam_result(case, duplicate=True)))
    assert split.outcome == "U"
    assert "split 1" in split.detail


def test_splinecam_empty_regions_and_coverage_are_reported(tmp_path: Path) -> None:
    case = make_case(ExactMLP.from_torch(seeded_torch_mlp((2, 6, 4, 1), 0)))
    result = splinecam_result(case, duplicate=True)
    regions = result["runs"][0]["regions"]
    regions[-1]["area"] = 0.0  # the duplicate becomes an empty sliver
    (finding,) = compare_splinecam(case, write(tmp_path, result))
    slice_area = float(2 * case.slice.half_width) ** 2
    covered = 0.1 * (len(regions) - 1) / slice_area
    assert f"1 regions of zero area, areas cover {covered:.3f} of the slice" in finding.detail


def test_failures_are_recorded(tmp_path: Path) -> None:
    case = make_case(examples.two_cones(), "hand")
    result = {"runs": [{"mode": "float64", "status": "timeout", "seconds": 600.0}]}
    (finding,) = compare_splinecam(case, write(tmp_path, result))
    assert finding.outcome == "F"
    # A crash on a case degenerate by construction is a genericity finding.
    result = {"runs": [{"mode": "float64", "status": "error", "error": "singular"}]}
    (finding,) = compare_splinecam(case, write(tmp_path, result))
    assert finding.outcome == "G"


def canonicalpoly_result(net: ExactMLP, drop: int = 0, flip: bool = False) -> dict[str, Any]:
    exact = complex_vertices(net)[drop:]
    verts: list[dict[str, Any]] = [
        {"point": [float(c) for c in v.point], "signs": list(v.signs)} for v in exact
    ]
    if flip:
        # The last nonzero sign decides no other neuron, so no point can carry the new sequence.
        signs = verts[0]["signs"]
        k = max(i for i, s in enumerate(signs) if s)
        signs[k] = -signs[k]
    run = {
        "mode": "float32",
        "status": "ok",
        "count": len(verts),
        "vertices": verts,
        "seconds": 0.0,
    }
    return {"runs": [run]}


@pytest.mark.parametrize("seed", range(3))
def test_canonicalpoly_agreement_and_differences(tmp_path: Path, seed: int) -> None:
    net = ExactMLP.from_torch(seeded_torch_mlp((2, 5, 3, 1), seed))
    case = make_case(net)
    (agree,) = compare_canonicalpoly(case, write(tmp_path, canonicalpoly_result(net)))
    assert agree.outcome == "agree"
    (missing,) = compare_canonicalpoly(case, write(tmp_path, canonicalpoly_result(net, drop=1)))
    assert missing.outcome == "E"
    assert "missing 1, extra 0" in missing.detail
    (signs,) = compare_canonicalpoly(case, write(tmp_path, canonicalpoly_result(net, flip=True)))
    assert signs.outcome == "E"
    assert "missing 1, extra 1" in signs.detail


def test_vertices_closer_than_the_tolerance_are_not_swapped(tmp_path: Path) -> None:
    # y = 0 and y = x / 8 - 2^-20 cut x = 0 at two points 2^-20 apart, far below the tolerance.
    # Paired by position, in the wrong order, they look like two vertices with wrong signs.
    hidden = Layer(
        QMatrix([[1, 0], [0, 1], [Fraction(-1, 8), 1]]), QMatrix.column([0, 0, Fraction(1, 2**20)])
    )
    net = ExactMLP((hidden, Layer(QMatrix([[1, 1, 1]]), QMatrix.column([1]))))
    result = canonicalpoly_result(net)
    for verts in (result["runs"][0]["vertices"], result["runs"][0]["vertices"][::-1]):
        result["runs"][0]["vertices"] = verts
        (finding,) = compare_canonicalpoly(make_case(net), write(tmp_path, result))
        assert finding.outcome == "agree"


def test_a_vertex_of_nearly_parallel_lines_is_numerical(tmp_path: Path) -> None:
    # Two lines whose directions differ by 2^-24: float32 cannot tell them from parallel ones.
    hidden = Layer(QMatrix([[1, 0], [1, Fraction(1, 2**24)]]), QMatrix.column([0, 1]))
    net = ExactMLP((hidden, Layer(QMatrix([[1, 1]]), QMatrix.column([1]))))
    exact = complex_vertices(net)
    far = [i for i, v in enumerate(exact) if v.signs[:2] == (0, 0)]
    result = canonicalpoly_result(net)
    del result["runs"][0]["vertices"][far[0]]
    (finding,) = compare_canonicalpoly(make_case(net), write(tmp_path, result))
    assert finding.outcome == "N"


def polypart_result(net: ExactMLP, h: Fraction) -> dict[str, Any]:
    box = Domain.box(net.input_dim, -h, h)
    full = enumerate_regions(net, box, lower_dimensional=False).full_dimensional
    points = [[fraction_to_string(v) for v in r.witness[: net.input_dim]] for r in full]
    run = {
        "mode": "exact",
        "status": "ok",
        "box_half_width": fraction_to_string(h),
        "count": len(points),
        "centroids": points,
        "seconds": 0.0,
    }
    return {"runs": [run]}


@pytest.mark.parametrize("n", [2, 3])
def test_polypart_agreement(tmp_path: Path, n: int) -> None:
    net = ExactMLP.from_torch(seeded_torch_mlp((n, 5, 1), 0))
    result = polypart_result(net, F(2))
    (finding,) = compare_polypart(make_case(net), write(tmp_path, result))
    assert finding.outcome == "agree"


def test_polypart_equal_counts_do_not_hide_a_missed_region(tmp_path: Path) -> None:
    net = ExactMLP.from_torch(seeded_torch_mlp((2, 5, 1), 0))
    result = polypart_result(net, F(2))
    centroids = result["runs"][0]["centroids"]
    centroids[0] = centroids[1]
    (finding,) = compare_polypart(make_case(net), write(tmp_path, result))
    assert finding.outcome == "U"
    assert finding.tool_count == finding.oracle_count
    assert finding.detail == "missed 1, split 1, unmatched 0"


def test_polypart_difference_on_a_degenerate_case_is_not_excused(tmp_path: Path) -> None:
    net = examples.concurrent_lines()
    result = polypart_result(net, F(2))
    run = result["runs"][0]
    run["centroids"].pop()
    run["count"] -= 1
    (finding,) = compare_polypart(make_case(net, "hand"), write(tmp_path, result))
    assert finding.outcome == "U"


def parx_result(net: ExactMLP) -> dict[str, Any]:
    full = enumerate_regions(
        net, Domain.whole_space(net.input_dim), lower_dimensional=False
    ).full_dimensional
    points = [r.witness[: net.input_dim] for r in full]
    run = {
        "mode": "float64",
        "status": "ok",
        "count": len(points),
        "centroids": [[fraction_to_string(v) for v in x] for x in points],
        "patterns": [
            "".join("1" if b else "0" for layer in net.activation_pattern(x) for b in layer)
            for x in points
        ],
        "bounded": [False] * len(points),
        "seconds": 0.0,
    }
    return {"runs": [run]}


@pytest.mark.parametrize("widths", [(2, 5, 1), (2, 4, 3, 1), (3, 4, 1)])
def test_parx_agreement(tmp_path: Path, widths: tuple[int, ...]) -> None:
    net = ExactMLP.from_torch(seeded_torch_mlp(widths, 0))
    (finding,) = compare_parx(make_case(net), write(tmp_path, parx_result(net)))
    assert finding.outcome == "agree"


def test_parx_reported_pattern_must_match_its_point(tmp_path: Path) -> None:
    net = ExactMLP.from_torch(seeded_torch_mlp((2, 5, 1), 0))
    result = parx_result(net)
    patterns = result["runs"][0]["patterns"]
    patterns[0] = patterns[0][::-1] if patterns[0] != patterns[0][::-1] else patterns[1]
    (finding,) = compare_parx(make_case(net), write(tmp_path, result))
    assert finding.outcome == "U"
    assert finding.detail.endswith("mislabelled 1")


def test_parx_missing_a_wide_region_is_unexplained(tmp_path: Path) -> None:
    net = ExactMLP.from_torch(seeded_torch_mlp((2, 5, 1), 0))
    result = parx_result(net)
    run = result["runs"][0]
    # Every region on R^n of a generic one-layer network is wider than 1e-8 at this scale.
    for key in ("centroids", "patterns", "bounded"):
        run[key].pop()
    run["count"] -= 1
    (finding,) = compare_parx(make_case(net), write(tmp_path, result))
    assert finding.outcome == "U"
    assert finding.detail.startswith("missed 1, split 0")
