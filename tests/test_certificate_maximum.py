"""Certified maxima: the standalone checker accepts right certificates and rejects altered ones."""

import copy
import importlib
import json
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

from _reference import seeded_torch_mlp
from mangrove.certificate import certify_maximum
from mangrove.exam import box_maximum
from mangrove.examples import concurrent_lines, two_cones
from mangrove.io import Provenance, dumps
from mangrove.network import ExactMLP

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "checker"))
check_maximum = importlib.import_module("check_maximum")  # a standalone script

LOWER, UPPER = [Fraction(-1, 2), Fraction(-3, 4)], [Fraction(1, 3), Fraction(1, 2)]


def document(net: ExactMLP) -> dict[str, Any]:
    doc: dict[str, Any] = json.loads(dumps(net, Provenance(source="test")))
    return doc


def certificate(net: ExactMLP, lower: list[Fraction], upper: list[Fraction]) -> dict[str, Any]:
    doc: dict[str, Any] = json.loads(json.dumps(certify_maximum(net, lower, upper)))
    return doc


@pytest.mark.parametrize("widths", [(2, 5, 1), (2, 4, 3, 1), (3, 5, 4, 1), (4, 6, 1)])
@pytest.mark.parametrize("seed", range(3))
def test_random_networks(widths: tuple[int, ...], seed: int) -> None:
    net = ExactMLP.from_torch(seeded_torch_mlp(widths, seed))
    n = widths[0]
    lower = [Fraction(-1, 2) + Fraction(k, 7) for k in range(n)]
    upper = [lo + Fraction(3, 5) for lo in lower]
    cert = certificate(net, lower, upper)
    assert check_maximum.check(document(net), cert) == box_maximum(net, lower, upper).value


@pytest.mark.parametrize("make", [two_cones, concurrent_lines])
def test_degenerate_networks(make: Any) -> None:
    net = make()
    cert = certificate(net, LOWER, UPPER)
    assert check_maximum.check(document(net), cert) == box_maximum(net, LOWER, UPPER).value


def rejected(net: ExactMLP, cert: dict[str, Any]) -> bool:
    try:
        check_maximum.check(document(net), cert)
    except check_maximum.Rejected:
        return True
    return False


def test_altered_certificates_are_rejected() -> None:
    net = ExactMLP.from_torch(seeded_torch_mlp((2, 5, 4, 1), 1))
    good = certificate(net, LOWER, UPPER)
    m = Fraction(good["maximum"])

    lower_claim = copy.deepcopy(good)  # a smaller maximum: some leaf bound must fail
    lower_claim["maximum"] = str(m - Fraction(1, 10**9))
    assert rejected(net, lower_claim)

    higher_claim = copy.deepcopy(good)  # a larger maximum: the point no longer reaches it
    higher_claim["maximum"] = str(m + Fraction(1, 10**9))
    assert rejected(net, higher_claim)

    shrunk = copy.deepcopy(good)  # a smaller box than the tree was built for
    shrunk["upper"][0] = str(Fraction(shrunk["upper"][0]) - Fraction(1, 10))
    assert rejected(net, shrunk)

    leaf = next(i for i, node in enumerate(good["nodes"]) if node[0] == "leaf" and node[2])
    dropped = copy.deepcopy(good)  # a bound without its multipliers
    dropped["nodes"][leaf][2] = []
    assert rejected(net, dropped)
