"""Read a fully connected ReLU network from an ONNX file, exactly.

The reader follows a single chain of operations from the input to the output and refuses a file it
does not fully understand: skipping one operation would give exact answers about another network.
It accepts ``Gemm``, ``MatMul``, ``Add``, ``Sub`` with constants, ``Relu``, and ``Flatten``,
``Reshape`` and ``Identity``, which do not change the values of a single input.

Needs the ``onnx`` package: ``pip install "mangrove-tropical[onnx]"``.
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from mangrove.exact import QMatrix
from mangrove.network import ExactMLP, Layer

__all__ = ["read_onnx"]

_SAME_VALUES = {"Flatten", "Reshape", "Identity"}


def read_onnx(path: Path | str) -> ExactMLP:
    """The network in an ONNX file, with every weight the rational number its float already is.

    Raises ``ValueError`` if the file holds anything but a chain of affine maps and ReLUs.
    """
    import onnx  # noqa: PLC0415 (an optional dependency)
    from onnx import numpy_helper  # noqa: PLC0415

    graph = onnx.load(str(path)).graph
    constants = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
    inputs = [v for v in graph.input if v.name not in constants]
    if len(inputs) != 1 or len(graph.output) != 1:
        raise ValueError("the network must have one input and one output")
    dims = [d.dim_value for d in inputs[0].type.tensor_type.shape.dim]
    # The first dimension is the batch; a symbolic one reads as 0.
    n = int(np.prod(dims[1:] if len(dims) > 1 else dims))
    if n < 1:
        raise ValueError("the input's size is not fixed")

    current = inputs[0].name
    chain = _Chain(n)
    for node in graph.node:
        if node.op_type == "Constant":
            constants[node.output[0]] = numpy_helper.to_array(node.attribute[0].t)
            continue
        if current not in node.input or len(node.output) != 1:
            raise ValueError(f"{node.op_type} {node.name!r} is not part of a single chain")
        if node.op_type == "Relu":
            chain.relu()
        elif node.op_type not in _SAME_VALUES:
            _affine(chain, node, current, constants)
        current = node.output[0]
    if current != graph.output[0].name:
        raise ValueError("the output is not the end of the chain")
    return chain.network()


def _affine(chain: _Chain, node: Any, current: str, constants: dict[str, np.ndarray]) -> None:
    others = [name for name in node.input if name != current]
    if any(name not in constants for name in others) or len(node.input) != len(others) + 1:
        raise ValueError(f"{node.op_type} {node.name!r} does not combine the chain with constants")
    values = [constants[name] for name in others]
    first = node.input[0] == current
    if node.op_type == "MatMul" and first:
        chain.multiply(values[0].T)
    elif node.op_type == "Add" or (node.op_type == "Sub" and first):
        chain.add(values[0], negative=node.op_type == "Sub")
    elif node.op_type == "Gemm" and first:
        attributes = {a.name: a for a in node.attribute}
        if any(attributes[k].f != 1.0 for k in ("alpha", "beta") if k in attributes) or (
            "transA" in attributes and attributes["transA"].i
        ):
            raise ValueError("Gemm with alpha, beta or transA is not supported")
        transposed = "transB" in attributes and attributes["transB"].i
        chain.multiply(values[0] if transposed else values[0].T)
        if len(values) > 1:
            chain.add(values[1], negative=False)
    else:
        raise ValueError(f"operation {node.op_type} is not supported")


class _Chain:
    """Affine maps composed exactly until a ReLU closes a layer."""

    def __init__(self, n: int) -> None:
        self.layers: list[Layer] = []
        self.width = n
        self.weight: QMatrix | None = None  # None is the identity
        self.bias = QMatrix.zeros(n, 1)

    def multiply(self, matrix: np.ndarray) -> None:
        if matrix.ndim != 2 or matrix.shape[1] != self.width:  # noqa: PLR2004
            raise ValueError(f"a weight of shape {matrix.shape} does not fit width {self.width}")
        w = QMatrix([[Fraction(float(v)) for v in row] for row in matrix])
        self.weight = w if self.weight is None else w @ self.weight
        self.bias = w @ self.bias
        self.width = len(matrix)

    def add(self, constant: np.ndarray, *, negative: bool) -> None:
        if constant.size not in (1, self.width):
            raise ValueError(f"a constant of size {constant.size} does not fit {self.width}")
        sign = -1 if negative else 1
        flat = np.broadcast_to(constant.ravel(), (self.width,))
        self.bias = self.bias + QMatrix.column([sign * Fraction(float(v)) for v in flat])

    def close(self) -> Layer:
        identity = [[Fraction(int(i == j)) for j in range(self.width)] for i in range(self.width)]
        return Layer(QMatrix(identity) if self.weight is None else self.weight, self.bias)

    def relu(self) -> None:
        self.layers.append(self.close())
        self.weight, self.bias = None, QMatrix.zeros(self.width, 1)

    def network(self) -> ExactMLP:
        return ExactMLP((*self.layers, self.close()))
