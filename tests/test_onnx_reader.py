"""The ONNX reader: exact on what it accepts, and no guessing about the rest."""

from __future__ import annotations

from fractions import Fraction as Q
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from _reference import seeded_torch_mlp
from mangrove.__main__ import main
from mangrove.exam import onnx_model
from mangrove.network import ExactMLP
from mangrove.onnx_reader import read_onnx

onnx = pytest.importorskip("onnx")


def write(path: Path, nodes: list[Any], constants: dict[str, Any], n: int, m: int) -> Path:
    from onnx import TensorProto, helper, numpy_helper  # noqa: PLC0415

    graph = helper.make_graph(
        nodes,
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, n])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, m])],
        [numpy_helper.from_array(np.asarray(v, np.float32), k) for k, v in constants.items()],
    )
    onnx.save(helper.make_model(graph), str(path))
    return path


def test_round_trip_is_exact(tmp_path: Path) -> None:
    net = ExactMLP.from_torch(seeded_torch_mlp((3, 5, 4, 1), 0))
    path = tmp_path / "net.onnx"
    path.write_bytes(onnx_model(net))
    assert read_onnx(path) == net


def test_matmul_add_sub_and_flatten(tmp_path: Path) -> None:
    node = onnx.helper.make_node
    # y = relu((x - (1, 2)) W + b) V, written the way exported networks often are.
    nodes = [
        node("Sub", ["x", "mean"], ["a"]),
        node("Flatten", ["a"], ["b"]),
        node("MatMul", ["b", "W"], ["c"]),
        node("Add", ["B", "c"], ["d"]),
        node("Relu", ["d"], ["e"]),
        node("MatMul", ["e", "V"], ["y"]),
    ]
    constants = {
        "mean": [[1, 2]],
        "W": [[1, 0, 2], [0, 1, -1]],
        "B": [0.5, -1, 0],
        "V": [[1], [2], [3]],
    }
    net = read_onnx(write(tmp_path / "n.onnx", nodes, constants, 2, 1))
    # x = (2, 4): x - mean = (1, 2); times W, plus B: (1.5, 1, 0); output 1.5 + 2 = 7/2.
    assert net([Q(2), Q(4)]) == (Q(7, 2),)


def test_refuses_what_it_does_not_understand(tmp_path: Path) -> None:
    node = onnx.helper.make_node
    w = {"W": [[1, 0], [0, 1]]}
    path = tmp_path / "n.onnx"
    with pytest.raises(ValueError, match="Sigmoid"):
        read_onnx(write(path, [node("Sigmoid", ["x"], ["y"])], w, 2, 2))
    residual = [node("MatMul", ["x", "W"], ["a"]), node("Add", ["a", "x"], ["y"])]
    write(path, residual, w, 2, 2)
    with pytest.raises(ValueError, match="constants"):
        read_onnx(path)
    write(path, [node("Relu", ["x"], ["a"]), node("Relu", ["x"], ["y"])], w, 2, 2)
    with pytest.raises(ValueError, match="single chain"):
        read_onnx(path)
    with pytest.raises(ValueError, match="Sub"):  # constant - x, not x - constant
        read_onnx(write(path, [node("Sub", ["W", "x"], ["y"])], w, 2, 2))


def test_the_command_line_bounds_an_onnx_network(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import importlib  # noqa: PLC0415
    import json  # noqa: PLC0415
    import sys  # noqa: PLC0415

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "checker"))
    checker = importlib.import_module("check_search")
    net = ExactMLP.from_torch(seeded_torch_mlp((2, 5, 1), 0))
    path, out = tmp_path / "net.onnx", tmp_path / "proof.json"
    path.write_bytes(onnx_model(net))
    assert main(["bound", str(path), "--lower=-1,0", "--upper=1/2,1", "-o", str(out)]) == 0
    assert "largest output" in capsys.readouterr().out
    cert = json.loads(out.read_text())
    doc = json.loads((tmp_path / "net.network.json").read_text())
    m = checker.check(doc, cert)
    for shift, word in ((1, "yes"), (-1, "no")):
        bound = f"--at-most={m + shift}"
        assert (
            main(["bound", str(path), "--lower=-1,0", "--upper=1/2,1", bound, "-o", str(out)]) == 0
        )
        assert capsys.readouterr().out.startswith(word)
