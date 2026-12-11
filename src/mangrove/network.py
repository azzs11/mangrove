"""Exact fully connected ReLU networks.

An :class:`ExactMLP` is the real-valued function a trained network denotes, with every parameter
an exact rational:

    N(x) = A_L ∘ σ ∘ A_{L-1} ∘ … ∘ σ ∘ A_1 (x),    A_l(x) = W_l x + b_l,  σ = ReLU (coordinatewise).

The last layer is affine with no ReLU, so the output can be negative (a logit). Because the
parameters are the exact values stored in float32 (decision 003, 3.1a), regions computed from this
object are the regions of the trained model itself, not of an approximation.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, SupportsFloat

from mangrove.exact import QMatrix, Scalar

if TYPE_CHECKING:
    import torch

__all__ = ["ExactMLP", "Layer"]

type Pattern = tuple[tuple[bool, ...], ...]


@dataclass(frozen=True, slots=True)
class Layer:
    """One affine map ``x ↦ W x + b`` with ``W`` of shape (out, in) and ``b`` of shape (out, 1)."""

    weight: QMatrix
    bias: QMatrix

    def __post_init__(self) -> None:
        n_out, _ = self.weight.shape
        if self.bias.shape != (n_out, 1):
            raise ValueError(
                f"bias shape {self.bias.shape} does not match weight {self.weight.shape}"
            )

    @property
    def in_dim(self) -> int:
        return self.weight.shape[1]

    @property
    def out_dim(self) -> int:
        return self.weight.shape[0]

    def apply(self, x: QMatrix) -> QMatrix:
        return self.weight @ x + self.bias


@dataclass(frozen=True, slots=True)
class ExactMLP:
    """A ReLU MLP with exact rational parameters; ReLU after every layer except the last."""

    layers: tuple[Layer, ...]

    def __post_init__(self) -> None:
        if not self.layers:
            raise ValueError("a network needs at least one layer")
        for prev, nxt in zip(self.layers, self.layers[1:], strict=False):
            if prev.out_dim != nxt.in_dim:
                raise ValueError(f"layer widths do not chain: {prev.out_dim} -> {nxt.in_dim}")

    # -- construction -------------------------------------------------------------------------

    @classmethod
    def from_float_parameters(
        cls,
        weights: Sequence[Sequence[Sequence[SupportsFloat]]],
        biases: Sequence[Sequence[SupportsFloat]],
    ) -> ExactMLP:
        """Build from float weight matrices and bias vectors, converting each value exactly."""
        if len(weights) != len(biases):
            raise ValueError("need one bias vector per weight matrix")
        layers = tuple(
            Layer(QMatrix.from_floats(w), QMatrix.from_floats([[v] for v in b]))
            for w, b in zip(weights, biases, strict=True)
        )
        return cls(layers)

    @classmethod
    def from_torch(cls, module: torch.nn.Module) -> ExactMLP:
        """Read a ``torch.nn.Sequential`` of the form Linear, ReLU, Linear, …, ReLU, Linear.

        Parameters are widened to float64 before conversion. Widening is exact for float32,
        float16 and bfloat16, so the rationals are the stored values.
        """
        # Imported here so that exact computations never pay torch's import cost.
        import torch  # noqa: PLC0415

        if not isinstance(module, torch.nn.Sequential):
            raise TypeError("expected torch.nn.Sequential")
        mods = list(module)
        linears = mods[0::2]
        relus = mods[1::2]
        if not linears or not all(isinstance(m, torch.nn.Linear) for m in linears):
            raise ValueError("expected Linear at every even position")
        if len(relus) != len(linears) - 1 or not all(isinstance(m, torch.nn.ReLU) for m in relus):
            raise ValueError("expected ReLU between consecutive Linear layers and none at the end")
        weights = []
        biases = []
        for lin in linears:
            assert isinstance(lin, torch.nn.Linear)
            w = lin.weight.detach().to("cpu", torch.float64).tolist()
            if lin.bias is None:
                b = [0.0] * lin.out_features
            else:
                b = lin.bias.detach().to("cpu", torch.float64).tolist()
            weights.append(w)
            biases.append(b)
        return cls.from_float_parameters(weights, biases)

    # -- shape --------------------------------------------------------------------------------

    @property
    def input_dim(self) -> int:
        return self.layers[0].in_dim

    @property
    def output_dim(self) -> int:
        return self.layers[-1].out_dim

    @property
    def hidden_widths(self) -> tuple[int, ...]:
        return tuple(layer.out_dim for layer in self.layers[:-1])

    # -- evaluation ---------------------------------------------------------------------------

    def _check_point(self, x: Sequence[Scalar]) -> QMatrix:
        if len(x) != self.input_dim:
            raise ValueError(f"expected a point of dimension {self.input_dim}, got {len(x)}")
        return QMatrix.column(x)

    def preactivations(self, x: Sequence[Scalar]) -> tuple[tuple[Fraction, ...], ...]:
        """Pre-activation values of every hidden layer at ``x``, in exact arithmetic."""
        h = self._check_point(x)
        out = []
        for layer in self.layers[:-1]:
            z = layer.apply(h)
            values = z.column_values()
            out.append(values)
            h = QMatrix.column(max(v, Fraction(0)) for v in values)
        return tuple(out)

    def activation_pattern(self, x: Sequence[Scalar]) -> Pattern:
        """Which hidden neurons are active (pre-activation > 0) at ``x``.

        Zero counts as inactive, the convention of Stargalla et al. (Def. 1), so every point gets
        exactly one pattern even on region boundaries.
        """
        return tuple(tuple(v > 0 for v in layer) for layer in self.preactivations(x))

    def __call__(self, x: Sequence[Scalar]) -> tuple[Fraction, ...]:
        h = self._check_point(x)
        for layer in self.layers[:-1]:
            h = QMatrix.column(max(v, Fraction(0)) for v in layer.apply(h).column_values())
        return self.layers[-1].apply(h).column_values()
