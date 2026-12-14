"""Branch and bound: equal to enumeration, sound against samples, and checked independently."""

from __future__ import annotations

import copy
import importlib
import json
import random
import sys
from fractions import Fraction as Q
from pathlib import Path
from typing import Any

import pytest

from _reference import seeded_torch_mlp
from mangrove.certificate import certify_maximum
from mangrove.exact import QMatrix
from mangrove.exam import box_maximum
from mangrove.examples import concurrent_lines, dead_neurons, two_cones
from mangrove.io import Provenance, dumps
from mangrove.network import ExactMLP, Layer
from mangrove.regions import TractabilityLimit
from mangrove.search import ExceededError, prove_at_most, search_maximum, upper_bound

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "checker"))
check_search = importlib.import_module("check_search")  # a standalone script

WIDTHS = [(1, 4, 1), (2, 6, 1), (2, 5, 4, 1), (3, 6, 5, 1), (4, 6, 4, 3, 1)]


def document(net: ExactMLP) -> dict[str, Any]:
    doc: dict[str, Any] = json.loads(dumps(net, Provenance(source="test")))
    return doc


def plain(cert: dict[str, Any]) -> dict[str, Any]:
    doc: dict[str, Any] = json.loads(json.dumps(cert))
    return doc


def box(n: int, seed: int) -> tuple[list[Q], list[Q]]:
    rng = random.Random(seed)
    lower = [Q(rng.randint(-90, 10), 70) for _ in range(n)]
    return lower, [lo + Q(rng.randint(5, 90), 70) for lo in lower]


def points(lower: list[Q], upper: list[Q], count: int) -> list[list[Q]]:
    """Random points of the box, half of them on its faces, where maxima like to be."""
    rng = random.Random(0)
    steps = [0, 1, *range(17), 16, 15]
    return [
        [lo + (hi - lo) * Q(rng.choice(steps), 16) for lo, hi in zip(lower, upper, strict=True)]
        for _ in range(count)
    ]


@pytest.mark.parametrize("widths", WIDTHS)
@pytest.mark.parametrize("seed", range(4))
def test_equals_enumeration_and_passes_the_checker(widths: tuple[int, ...], seed: int) -> None:
    net = ExactMLP.from_torch(seeded_torch_mlp(widths, seed))
    lower, upper = box(widths[0], seed)
    cert = plain(search_maximum(net, lower, upper))
    expected = box_maximum(net, lower, upper).value
    assert Q(cert["maximum"]) == expected
    assert check_search.check(document(net), cert) == expected


@pytest.mark.parametrize("make", [two_cones, concurrent_lines, dead_neurons])
def test_degenerate_networks(make: Any) -> None:
    net = make()
    if net.output_dim != 1:
        pytest.skip("one output")
    lower, upper = [Q(-1, 2), Q(-3, 4)], [Q(1, 3), Q(1, 2)]
    cert = plain(search_maximum(net, lower, upper))
    assert check_search.check(document(net), cert) == box_maximum(net, lower, upper).value


@pytest.mark.parametrize("widths", WIDTHS)
@pytest.mark.parametrize("bits", [3, 12, 64])
def test_the_bound_is_never_below_a_value(widths: tuple[int, ...], bits: int) -> None:
    # Few bits make the rounding coarse, so an error in its direction would show here.
    for seed in range(4):
        net = ExactMLP.from_torch(seeded_torch_mlp(widths, seed))
        lower, upper = box(widths[0], seed)
        bound = upper_bound(net, lower, upper, bits=bits)
        assert all(net(x)[0] <= bound for x in points(lower, upper, 150))


@pytest.mark.parametrize("bits", [5, 64])
def test_the_checker_computes_the_same_bound(bits: int) -> None:
    # Two implementations of one definition, down to the last integer.
    for seed in range(6):
        net = ExactMLP.from_torch(seeded_torch_mlp((3, 6, 5, 1), seed))
        lower, upper = box(3, seed)
        stages = check_search.affine_stages(document(net), [[Q(1), Q(0)]])
        fixed = [check_search.integers(rows) for rows in stages]
        theirs = check_search.upper_bound(stages, fixed, lower, upper, 1 << bits)
        assert Q(theirs, 1 << bits) == upper_bound(net, lower, upper, bits=bits)


def test_a_bound_by_hand() -> None:
    # f = relu(x) on [-1, 1]. The chord of relu over [-1, 1] is (x + 1) / 2, at most 1; the
    # bound is exact there. g = -relu(x) is at most 0, and x > -(-1) fails, so relu(x) >= 0 is used.
    def net(sign: int) -> ExactMLP:
        return ExactMLP(
            (
                Layer(QMatrix([[Q(1)]]), QMatrix.column([Q(0)])),
                Layer(QMatrix([[Q(sign)]]), QMatrix.column([Q(0)])),
            )
        )

    assert upper_bound(net(1), [Q(-1)], [Q(1)]) == 1
    assert upper_bound(net(-1), [Q(-1)], [Q(1)]) == 0


def test_bounds_and_counterexamples() -> None:
    net = ExactMLP.from_torch(seeded_torch_mlp((2, 6, 5, 1), 3))
    lower, upper = box(2, 3)
    m = box_maximum(net, lower, upper).value
    for margin in (Q(1), Q(1, 10**6), Q(0)):  # the bound may be the maximum itself
        cert = plain(prove_at_most(net, lower, upper, m + margin))
        assert check_search.check(document(net), cert) == m + margin
    with pytest.raises(ExceededError) as found:
        prove_at_most(net, lower, upper, m - Q(1, 10**9))
    assert net(found.value.point)[0] == found.value.value > m - Q(1, 10**9)
    inside = zip(lower, found.value.point, upper, strict=True)
    assert all(lo <= x <= hi for lo, x, hi in inside)


def test_several_outputs_agree_with_the_tree() -> None:
    net = ExactMLP.from_torch(seeded_torch_mlp((3, 6, 5, 3), 2))
    objective = [
        ((Q(-1), Q(1), Q(0)), Q(0)),
        ((Q(-1), Q(0), Q(1)), Q(1, 7)),
    ]
    lower, upper = [Q(-1, 2)] * 3, [Q(1, 2)] * 3
    cert = plain(search_maximum(net, lower, upper, objective))
    tree = certify_maximum(net, lower, upper, objective)
    assert check_search.check(document(net), cert) == Q(tree["maximum"])


def rejected(net: ExactMLP, cert: dict[str, Any]) -> bool:
    try:
        check_search.check(document(net), cert)
    except check_search.Rejected:
        return True
    return False


def test_altered_certificates_are_rejected() -> None:
    net = ExactMLP.from_torch(seeded_torch_mlp((2, 8, 6, 1), 1))
    lower, upper = [Q(-1), Q(-1)], [Q(1), Q(1)]
    good = plain(search_maximum(net, lower, upper))
    m = Q(good["maximum"])
    kinds = [part[0] for part in good["parts"]]
    assert {"cut", "tree", "bound"} == set(kinds)

    for shift in (Q(-1, 10**9), Q(1, 10**9)):
        moved = copy.deepcopy(good)
        moved["maximum"] = str(m + shift)
        assert rejected(net, moved)

    lazy = copy.deepcopy(good)  # dismiss the part that holds the maximum
    lazy["parts"][kinds.index("tree")] = ["bound"]
    assert rejected(net, lazy)

    whole = copy.deepcopy(good)  # dismiss the whole box at once
    whole["parts"] = [["bound"]]
    assert rejected(net, whole)

    short = copy.deepcopy(good)  # leave a part of the box out
    short["parts"].pop()
    assert rejected(net, short)

    extra = copy.deepcopy(good)
    extra["parts"].append(["bound"])
    assert rejected(net, extra)

    astray = copy.deepcopy(good)  # a cut outside the box would leave a gap
    astray["parts"][kinds.index("cut")][2] = "5/1"
    assert rejected(net, astray)

    wider = copy.deepcopy(good)  # the same proof for a larger box
    wider["upper"][0] = "2/1"
    assert rejected(net, wider)

    tight = plain(prove_at_most(net, lower, upper, m))
    tight["at_most"] = str(m - Q(1, 10**9))
    assert rejected(net, tight)


def test_limits_and_bad_questions() -> None:
    net = ExactMLP.from_torch(seeded_torch_mlp((2, 8, 8, 1), 0))
    with pytest.raises(TractabilityLimit):
        search_maximum(net, [Q(-1)] * 2, [Q(1)] * 2, time_limit=0.0)
    with pytest.raises(ValueError, match="positive length"):
        search_maximum(net, [Q(0)] * 2, [Q(0)] * 2)
    with pytest.raises(ValueError, match="one lower"):
        search_maximum(net, [Q(0)], [Q(1)])
