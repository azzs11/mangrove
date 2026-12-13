"""The command line, run in process, with its answers compared to the library's."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from mangrove.__main__ import main

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
LAB = json.loads((FIXTURES / "lab.json").read_text(encoding="utf-8"))[4]
FILM = json.loads((FIXTURES / "film.json").read_text(encoding="utf-8"))[1]


@pytest.fixture
def network(tmp_path: Path) -> Path:
    path = tmp_path / "network.json"
    path.write_text(json.dumps(LAB["network"]), encoding="utf-8")
    return path


def test_count(network: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["count", str(network)]) == 0
    numbers = [int(line.split()[0]) for line in capsys.readouterr().out.splitlines()]
    assert [numbers[0], numbers[1], numbers[3]] == [LAB["r2"], LAB["r4"], LAB["r6"]]


def test_certify_is_accepted_by_the_checker(network: Path, tmp_path: Path) -> None:
    out = tmp_path / "proof.json"
    assert main(["certify", str(network), "-o", str(out), "--box", "3/2"]) == 0
    checker = [sys.executable, str(ROOT / "checker" / "check_count.py"), str(network), str(out)]
    assert "verified" in subprocess.run(checker, capture_output=True, text=True, check=True).stdout


def test_film(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    paths = []
    for k, net in enumerate(FILM["networks"]):
        paths.append(tmp_path / f"{k}.json")
        paths[-1].write_text(json.dumps(net), encoding="utf-8")
    assert main(["film", *map(str, paths)]) == 0
    assert f"{len(FILM['events'])} events" in capsys.readouterr().out


@pytest.mark.parametrize("text", [None, "{}", "not json"])
def test_bad_input_is_one_line(
    text: str | None, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "x.json"
    if text is not None:
        path.write_text(text, encoding="utf-8")
    assert main(["count", str(path)]) == 1
    assert len(capsys.readouterr().err.splitlines()) == 1
