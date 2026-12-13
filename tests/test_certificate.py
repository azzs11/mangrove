"""Certified counts: the standalone checker accepts right certificates and rejects altered ones."""

import copy
import importlib
import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

from _reference import seeded_torch_mlp
from mangrove.certificate import certify_count
from mangrove.examples import (
    concurrent_lines,
    dead_neurons,
    duplicated_neurons,
    stargalla_figure_1,
    two_cones,
)
from mangrove.io import Provenance, dumps, loads
from mangrove.network import ExactMLP
from mangrove.regions import Domain, count_regions

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "checker"))
check_count = importlib.import_module("check_count")  # a standalone script, not in the package

LAB = json.loads((ROOT / "tests" / "fixtures" / "lab.json").read_text(encoding="utf-8"))


def document(net: ExactMLP) -> dict[str, Any]:
    doc: dict[str, Any] = json.loads(dumps(net, Provenance(source="test")))
    return doc


def assert_certified(net: ExactMLP, half_width: Fraction = Fraction(1)) -> None:
    domain = Domain.box(net.input_dim, -half_width, half_width)
    expected = count_regions(net, domain, lower_dimensional=False).r2
    certificate = json.loads(json.dumps(certify_count(net, half_width)))
    assert check_count.check(document(net), certificate) == expected


@pytest.mark.parametrize(
    "make", [stargalla_figure_1, two_cones, concurrent_lines, duplicated_neurons, dead_neurons]
)
def test_degenerate_networks(make: Any) -> None:
    assert_certified(make(), Fraction(3, 2))


@pytest.mark.parametrize(
    "widths", [(1, 5, 1), (2, 5, 4, 1), (3, 5, 4, 1), (4, 5, 2), (2, 3, 3, 3, 1)]
)
@pytest.mark.parametrize("seed", range(3))
def test_random_networks(widths: tuple[int, ...], seed: int) -> None:
    assert_certified(ExactMLP.from_torch(seeded_torch_mlp(widths, seed)))


@pytest.mark.parametrize("case", LAB, ids=lambda c: f"{c['data']}-{c['seed']}-b{c['bits']}")
def test_trained_networks_of_the_lab(case: dict[str, Any]) -> None:
    net, _ = loads(json.dumps(case["network"]))
    assert check_count.check(case["network"], certify_count(net)) == case["r2"]


@pytest.fixture(scope="module")
def good() -> tuple[dict[str, Any], dict[str, Any]]:
    net = ExactMLP.from_torch(seeded_torch_mlp((2, 5, 4, 1), 0))
    return document(net), certify_count(net)


def _positions(certificate: dict[str, Any], kinds: tuple[str, ...]) -> list[int]:
    return [i for i, node in enumerate(certificate["nodes"]) if node[0] in kinds]


def _rejected(network: dict[str, Any], certificate: dict[str, Any]) -> bool:
    try:
        check_count.check(network, certificate)
    except check_count.Rejected:
        return True
    return False


def test_every_altered_proof_is_rejected(good: tuple[dict[str, Any], dict[str, Any]]) -> None:
    network, certificate = good
    closed = _positions(certificate, ("on", "off"))
    assert len(closed) >= 10
    for i in closed:
        flipped = copy.deepcopy(certificate)
        flipped["nodes"][i][0] = "on" if certificate["nodes"][i][0] == "off" else "off"
        assert _rejected(network, flipped)
        if certificate["nodes"][i][1]:
            changed = copy.deepcopy(certificate)
            changed["nodes"][i][1].pop()
            assert _rejected(network, changed)
            negative = copy.deepcopy(certificate)
            negative["nodes"][i][1][0][1] = "-1/7"
            assert _rejected(network, negative)


def test_a_dropped_region_is_rejected() -> None:
    # A split right above two leaves, rewritten as if one side were empty and the count lowered.
    quadrants = [[1.0, 0.0], [0.0, 1.0]]
    net = ExactMLP.from_float_parameters([quadrants, [[1.0, 1.0]]], [[0.0, 0.0], [0.0]])
    network, certificate = document(net), certify_count(net)
    nodes = certificate["nodes"]
    spots = [
        i
        for i in _positions(certificate, ("split",))
        if [x[0] for x in nodes[i + 1 : i + 3]] == ["leaf", "leaf"]
    ]
    assert len(spots) == 2
    for i in spots:
        for side, kept in (("on", nodes[i + 1]), ("off", nodes[i + 2])):
            shorter = copy.deepcopy(certificate)
            shorter["nodes"][i : i + 3] = [[side, []], kept]
            shorter["regions"] -= 1
            assert _rejected(network, shorter)


def test_one_region_cannot_be_counted_twice() -> None:
    # The second neuron is 0 everywhere. "Splitting" on it would give every region two leaves.
    net = ExactMLP.from_float_parameters([[[1.0], [0.0]], [[1.0, 1.0]]], [[0.0, 0.0], [0.0]])
    certificate = certify_count(net)
    assert check_count.check(document(net), certificate) == 2
    right, left = ["leaf", ["1/2"]], ["leaf", ["-1/2"]]
    nodes = [["split"], ["split"], right, right, ["split"], left, left]
    assert _rejected(document(net), certificate | {"nodes": nodes, "regions": 4})


def test_other_alterations_are_rejected(good: tuple[dict[str, Any], dict[str, Any]]) -> None:
    network, certificate = good
    for change in (
        {"regions": certificate["regions"] + 1},
        {"nodes": certificate["nodes"][:-1]},
        {"nodes": [*certificate["nodes"], ["leaf", ["0/1", "0/1"]]]},
        {"half_width": "2/1"},
    ):
        assert _rejected(network, certificate | change)
    for i in _positions(certificate, ("leaf",)):
        moved = copy.deepcopy(certificate)
        moved["nodes"][i][1] = ["1/1", "1/1"]  # a corner of the box is not inside it
        assert _rejected(network, moved)
    other = document(ExactMLP.from_torch(seeded_torch_mlp((2, 5, 4, 1), 1)))
    assert _rejected(other, certificate)


def test_command_line_runs_without_site_packages(
    good: tuple[dict[str, Any], dict[str, Any]], tmp_path: Path
) -> None:
    network, certificate = good
    for name, content in (
        ("n", network),
        ("c", certificate),
        ("bad", certificate | {"regions": 1}),
    ):
        (tmp_path / f"{name}.json").write_text(json.dumps(content), encoding="utf-8")
    script = str(ROOT / "checker" / "check_count.py")

    def run(name: str) -> subprocess.CompletedProcess[str]:
        command = [
            sys.executable,
            "-I",
            "-S",
            script,
            str(tmp_path / "n.json"),
            str(tmp_path / name),
        ]
        return subprocess.run(command, capture_output=True, text=True, check=False)

    assert run("c.json").stdout.startswith(f"verified: {certificate['regions']} ")
    assert run("bad.json").returncode != 0
