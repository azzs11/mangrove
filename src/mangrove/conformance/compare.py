"""Compare tool results with the exact oracle and classify every difference.

Classes, decided by checks wherever possible:

- ``D`` definition: the tool's count equals the oracle's count under another definition;
- ``G`` genericity: the case is degenerate by construction (``kind == "hand"``);
- ``N`` numerical: every region the tool missed or added is thinner than the tool's tolerance;
- ``F`` failure: error or timeout;
- ``U`` unexplained: none of the above, to be investigated by hand.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

from mangrove.conformance.suite import Case
from mangrove.exact import parse_fraction
from mangrove.polyhedra import closure, linf_inradius
from mangrove.regions import (
    AffineMap,
    Domain,
    TractabilityLimit,
    complex_vertices,
    count_regions,
    enumerate_regions,
    function_pieces,
    realise_sign_sequence,
    zero_set_condition,
    zero_set_rank,
)

__all__ = [
    "Finding",
    "compare_canonicalpoly",
    "compare_parx",
    "compare_polypart",
    "compare_splinecam",
    "compare_tropicalnn",
]

type Outcome = Literal["agree", "D", "G", "N", "F", "E", "U", "oracle-limit"]

# HiGHSMode keeps a region only if its Euclidean Chebyshev inradius exceeds this
# (TropicalNN.jl 784f199, src/polyhedra.jl: HIGHS_DEFAULT_TOL = 1e-6). Exact value of the float.
HIGHS_TOLERANCE = Fraction(1e-6)
# parx 0.1.3 drops a region whose Chebyshev radius is below this (methods/exact_python.py,
# _SLACK_TOL). Exact value of the float.
PARX_TOLERANCE = Fraction(1e-8)


@dataclass(frozen=True, slots=True)
class Finding:
    case: str
    kind: str
    tool: str
    mode: str
    outcome: Outcome
    tool_count: int | None
    oracle_count: int | None
    detail: str
    tool_seconds: float | None = None

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def _parse_map(region: dict[str, Any]) -> AffineMap:
    matrix = tuple(tuple(parse_fraction(v) for v in row) for row in region["matrix"])
    offset = tuple(parse_fraction(v) for v in region["offset"])
    return matrix, offset


def _below_tolerance(rho: Fraction | None, n: int, tol: Fraction) -> bool | None:
    """Whether the Euclidean inradius r is below ``tol``, given ρ ≤ r ≤ √n ρ; None if undecided."""
    if rho is None:
        return True
    if n * rho * rho < tol * tol:
        return True
    if rho >= tol:
        return False
    return None


def compare_tropicalnn(
    case: Case, result_path: Path, *, oracle_time_limit: float = 300.0
) -> list[Finding]:
    """TropicalNN.jl regions on R^n against the oracle's Definition 4 pieces on R^n."""
    result = json.loads(result_path.read_text(encoding="utf-8"))
    n = case.network.input_dim
    domain = Domain.whole_space(n)
    try:
        enum = enumerate_regions(
            case.network, domain, lower_dimensional=False, time_limit=oracle_time_limit
        )
    except TractabilityLimit as exc:
        return [
            Finding(
                case.name,
                case.kind,
                "tropicalnn",
                run["mode"],
                "oracle-limit",
                run.get("count"),
                None,
                str(exc),
                run.get("seconds"),
            )
            for run in result["runs"]
        ]
    pieces = function_pieces(enum).open_connected
    oracle_maps = Counter(p.affine_map for p in pieces)
    findings = []
    for run in result["runs"]:
        mode = run["mode"]
        common = (case.name, case.kind, "tropicalnn", mode)
        if run["status"] != "ok":
            findings.append(_failure(case, common, run, len(pieces)))
            continue
        tool_maps = Counter(_parse_map(r) for r in run["regions"])
        count = run["count"]
        if tool_maps == oracle_maps:
            findings.append(Finding(*common, "agree", count, len(pieces), "", run["seconds"]))
            continue
        missing = oracle_maps - tool_maps
        extra = tool_maps - oracle_maps
        detail = f"missing {sum(missing.values())} piece(s), extra {sum(extra.values())}"
        outcome: Outcome = "U"
        if count != len(pieces) and count in _other_counts(case):
            outcome = "D"
            detail += f"; count {count} equals another definition's count"
        elif case.kind == "hand":
            outcome = "G"
        elif mode == "highs" and not extra and missing:
            # Every missed piece is thin: decide from the exact inradius of its regions.
            thin = []
            full = enum.full_dimensional
            for piece in pieces:
                if piece.affine_map not in missing:
                    continue
                radii = [linf_inradius(closure(full[i].constraints), n) for i in piece.regions]
                thin.append(all(_below_tolerance(r, n, HIGHS_TOLERANCE) for r in radii))
            if thin and all(thin):
                outcome = "N"
                detail += "; every missed piece is thinner than the 1e-6 tolerance"
        findings.append(Finding(*common, outcome, count, len(pieces), detail, run["seconds"]))
    return findings


def _other_counts(case: Case) -> set[int]:
    c = count_regions(case.network, Domain.whole_space(case.network.input_dim))
    return {c.r1 or -1, c.r2, c.r5, c.r6}


# SplineCam states no tolerance; the suite fixes 1e-6 for such tools. Extra regions are
# judged by area, the quantity SplineCam itself reports, at the square of that length.
DEFAULT_TOLERANCE = Fraction(1, 10**6)


# Relative area below which a reported region is empty, and the tolerance on total coverage.
AREA_TOLERANCE = 1e-6


def compare_splinecam(
    case: Case, result_path: Path, *, oracle_time_limit: float = 300.0
) -> list[Finding]:
    """SplineCam regions on the 2D slice against the oracle's activation regions there (R2).

    Each SplineCam region is identified by the exact activation pattern of the full network at
    its vertex mean (mapped back to input space by SplineCam's own projection), so the match
    does not depend on SplineCam's coordinates.
    """
    result = json.loads(result_path.read_text(encoding="utf-8"))
    run = result["runs"][0]
    common = (case.name, case.kind, "splinecam", run["mode"])
    local = case.slice.network_on_slice(case.network)
    try:
        enum = enumerate_regions(
            local, case.slice.domain(), lower_dimensional=False, time_limit=oracle_time_limit
        )
    except TractabilityLimit as exc:
        return [
            Finding(*common, "oracle-limit", run.get("count"), None, str(exc), run.get("seconds"))
        ]
    full = enum.full_dimensional
    by_pattern = {r.pattern: r for r in full}
    if run["status"] != "ok":
        return [_failure(case, common, run, len(full))]

    hits: Counter[tuple[tuple[bool, ...], ...]] = Counter()
    extra_areas: list[float] = []
    for region in run["regions"]:
        x = [Fraction(v) for v in region["mean"]]  # exact value of each float
        pattern = case.network.activation_pattern(x)
        if pattern in by_pattern:
            hits[pattern] += 1
        else:
            extra_areas.append(region["area"])
    missing = [p for p in by_pattern if hits[p] == 0]
    split = sum(c - 1 for c in hits.values() if c > 1)
    count = run["count"]
    if not missing and not split and not extra_areas:
        return [Finding(*common, "agree", count, len(full), "", run["seconds"])]

    detail = f"missed {len(missing)}, split {split}, unmatched {len(extra_areas)}"
    # The regions of a partition tile the slice, so their areas must sum to its area, and none
    # may be empty. SplineCam reports areas in the slice's own coordinates; the directions are
    # orthonormal up to float rounding, so the slice has area (2h)^2 there.
    slice_area = float(2 * case.slice.half_width) ** 2
    areas = [float(r["area"]) for r in run["regions"]]
    empty = sum(a <= AREA_TOLERANCE * slice_area for a in areas)
    covered = sum(areas) / slice_area
    if empty or abs(covered - 1) > AREA_TOLERANCE:
        detail += f"; {empty} regions of zero area, areas cover {covered:.3f} of the slice"
    outcome: Outcome = "U"
    counts = count_regions(local, case.slice.domain())
    if count != len(full) and count in {counts.r1 or -1, counts.r4, counts.r5, counts.r6}:
        outcome = "D"
        detail += f"; count {count} equals another definition's count"
    elif case.kind == "hand":
        outcome = "G"
    elif not split:
        thin_missing = all(
            _below_tolerance(
                linf_inradius(
                    (*case.slice.domain().constraints, *closure(by_pattern[p].constraints)), 2
                ),
                2,
                DEFAULT_TOLERANCE,
            )
            for p in missing
        )
        tiny_extra = all(a < float(DEFAULT_TOLERANCE) ** 2 for a in extra_areas)
        if thin_missing and tiny_extra:
            outcome = "N"
            detail += "; every missed region is thinner than 1e-6 and every unmatched one is tiny"
    return [Finding(*common, outcome, count, len(full), detail, run["seconds"])]


# canonicalpoly works in float32. A vertex must lie within this relative ℓ∞ distance of its exact
# position, and one within 10 times it counts as numerical.
FLOAT32_EPSILON = Fraction(1, 2**23)
VERTEX_TOLERANCE = Fraction(1, 10**4)


def _close(x: tuple[Fraction, ...], v: tuple[Fraction, ...], tol: Fraction) -> bool:
    scale = max([Fraction(1), *(abs(c) for c in v)])
    return max(abs(a - b) for a, b in zip(x, v, strict=True)) <= tol * scale


def compare_canonicalpoly(
    case: Case, result_path: Path, *, oracle_time_limit: float = 300.0
) -> list[Finding]:
    """canonicalpoly's vertices and sign sequences against the oracle's complex vertices."""
    result = json.loads(result_path.read_text(encoding="utf-8"))
    run = result["runs"][0]
    common = (case.name, case.kind, "canonicalpoly", run["mode"])
    try:
        exact = complex_vertices(case.network, time_limit=oracle_time_limit)
    except TractabilityLimit as exc:
        return [
            Finding(*common, "oracle-limit", run.get("count"), None, str(exc), run.get("seconds"))
        ]
    if run["status"] != "ok":
        return [_failure(case, common, run, len(exact))]

    # A vertex is determined by its sign sequence: the zeros name its equations. Matching by
    # sequence keeps two vertices apart however close they lie; matching by position does not.
    tool = {tuple(v["signs"]): tuple(Fraction(c) for c in v["point"]) for v in run["vertices"]}
    oracle = {v.signs: v.point for v in exact}
    near = 10 * VERTEX_TOLERANCE

    def blurred(signs: tuple[int, ...]) -> bool:
        """Whether float32 rounding of the equations can already make them singular."""
        condition = zero_set_condition(case.network, signs)
        return condition is not None and condition * len(exact[0].point) >= 1 / FLOAT32_EPSILON

    shared = oracle.keys() & tool.keys()
    misplaced = [s for s in shared if not _close(tool[s], oracle[s], VERTEX_TOLERANCE)]
    missing = [s for s in oracle if s not in tool]
    extra = [s for s in tool if s not in oracle]
    count = run["count"]
    if not misplaced and not missing and not extra:
        return [Finding(*common, "agree", count, len(exact), "", run["seconds"])]

    detail = f"missing {len(missing)}, extra {len(extra)}, misplaced {len(misplaced)}"
    # An extra vertex whose sign sequence no point of R^n carries is certified spurious by an
    # exact LP. If its equations have rank below n, it came from a singular system solved without
    # a rank test: the zero sets are parallel there and never meet.
    spurious = [s for s in extra if realise_sign_sequence(case.network, s) is None]
    singular = sum(zero_set_rank(case.network, s) < case.network.input_dim for s in spurious)
    if extra:
        detail += (
            f"; {len(spurious)} of the extra vertices certified spurious, {singular} of them"
            " from an exactly singular system"
        )
    far = [s for s in misplaced if not _close(tool[s], oracle[s], near) and not blurred(s)]
    lost = [s for s in missing if not blurred(s)]
    outcome: Outcome = "U"
    if case.kind == "hand":
        outcome = "G"
    elif not extra and not far and not lost:
        outcome = "N"
        detail += "; each within 1e-3 of its place, or from equations float32 cannot tell from"
        detail += " singular ones"
    elif len(spurious) == len(extra) and not far:
        # Each missing vertex is exact: its point carries its sequence, by construction.
        outcome = "E"
    return [Finding(*common, outcome, count, len(exact), detail, run["seconds"])]


def compare_polypart(
    case: Case, result_path: Path, *, oracle_time_limit: float = 300.0
) -> list[Finding]:
    """polypart's cells on the box ``[-h, h]^n`` against the oracle's activation regions there.

    This checks the oracle as much as the tool: both are exact and neither assumes general
    position, so no difference can be excused as numerical or degenerate. Each cell is named by
    the exact activation pattern at its vertex mean. Agreement means that cells and regions
    correspond one to one, not only that their numbers match.
    """
    result = json.loads(result_path.read_text(encoding="utf-8"))
    run = result["runs"][0]
    common = (case.name, case.kind, "polypart", run["mode"])
    h = parse_fraction(run["box_half_width"])
    domain = Domain.box(case.network.input_dim, -h, h)
    try:
        enum = enumerate_regions(
            case.network, domain, lower_dimensional=False, time_limit=oracle_time_limit
        )
    except TractabilityLimit as exc:
        return [
            Finding(*common, "oracle-limit", run.get("count"), None, str(exc), run.get("seconds"))
        ]
    expected = {r.pattern for r in enum.full_dimensional}
    if run["status"] != "ok":
        message = run.get("error", run["status"])[:300]
        detail = f"{run['status']}: {message}"
        return [Finding(*common, "F", None, len(expected), detail, run.get("seconds"))]

    hits = Counter(
        case.network.activation_pattern([parse_fraction(v) for v in x]) for x in run["centroids"]
    )
    missed = len(expected - hits.keys())
    unmatched = sum(c for p, c in hits.items() if p not in expected)
    split = sum(c - 1 for p, c in hits.items() if p in expected)
    count = run["count"]
    agree = not (missed or unmatched or split) and count == len(expected)
    detail = "" if agree else f"missed {missed}, split {split}, unmatched {unmatched}"
    outcome: Outcome = "agree" if agree else "U"
    return [Finding(*common, outcome, count, len(expected), detail, run["seconds"])]


def compare_parx(
    case: Case, result_path: Path, *, oracle_time_limit: float = 300.0
) -> list[Finding]:
    """parx's regions on R^n against the oracle's full-dimensional activation regions there.

    Each region is named by the exact activation pattern at parx's Chebyshev centre, a point
    whose float coordinates are taken as exact rationals; the pattern parx itself reports is
    checked against it. Missed regions all thinner than parx's 1e-8 radius are numerical (N).
    """
    result = json.loads(result_path.read_text(encoding="utf-8"))
    run = result["runs"][0]
    common = (case.name, case.kind, "parx", run["mode"])
    n = case.network.input_dim
    try:
        enum = enumerate_regions(
            case.network,
            Domain.whole_space(n),
            lower_dimensional=False,
            time_limit=oracle_time_limit,
        )
    except TractabilityLimit as exc:
        return [
            Finding(*common, "oracle-limit", run.get("count"), None, str(exc), run.get("seconds"))
        ]
    regions = {r.pattern: r for r in enum.full_dimensional}
    if run["status"] != "ok":
        return [_failure(case, common, run, len(regions))]

    def bits(p: tuple[tuple[bool, ...], ...]) -> str:
        return "".join("1" if b else "0" for layer in p for b in layer)

    named = [
        case.network.activation_pattern([parse_fraction(v) for v in x]) for x in run["centroids"]
    ]
    mislabelled = sum(bits(p) != q for p, q in zip(named, run["patterns"], strict=True))
    hits = Counter(named)
    missed = [p for p in regions if p not in hits]
    unmatched = sum(c for p, c in hits.items() if p not in regions)
    split = sum(c - 1 for p, c in hits.items() if p in regions)
    count = run["count"]
    if not (missed or unmatched or split or mislabelled) and count == len(regions):
        return [Finding(*common, "agree", count, len(regions), "", run["seconds"])]
    detail = (
        f"missed {len(missed)}, split {split}, unmatched {unmatched}, mislabelled {mislabelled}"
    )
    outcome: Outcome = "U"
    if case.kind == "hand":
        outcome = "G"
    elif missed and not (unmatched or split or mislabelled):
        radii = [linf_inradius(closure(regions[p].constraints), n) for p in missed]
        if all(_below_tolerance(r, n, PARX_TOLERANCE) for r in radii):
            outcome = "N"
            detail += "; every missed region is thinner than the 1e-8 radius"
    return [Finding(*common, outcome, count, len(regions), detail, run["seconds"])]


def _failure(
    case: Case, common: tuple[str, str, str, str], run: dict[str, Any], oracle: int | None
) -> Finding:
    """A crash on a case that is degenerate by construction is a genericity finding (G);
    anything else that stops a tool, and every timeout, is a failure (F)."""
    outcome: Outcome = "G" if case.kind == "hand" and run["status"] == "error" else "F"
    message = run.get("error", run["status"])[:300]
    return Finding(
        *common, outcome, None, oracle, f"{run['status']}: {message}", run.get("seconds")
    )
