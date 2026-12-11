from fractions import Fraction

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from _reference import mlp_forward, rationals, seeded_torch_mlp
from mangrove.exact import exact_from_float
from mangrove.network import ExactMLP

WIDTHS = [(2, 5, 1), (3, 4, 4, 2), (4, 3, 3, 3, 1)]


@pytest.mark.parametrize("widths", WIDTHS)
@pytest.mark.parametrize("seed", [0, 1])
def test_parameters_are_the_stored_float32_values(widths: tuple[int, ...], seed: int) -> None:
    model = seeded_torch_mlp(widths, seed)
    net = ExactMLP.from_torch(model)
    linears = [m for m in model if isinstance(m, torch.nn.Linear)]
    for layer, lin in zip(net.layers, linears, strict=True):
        for exact_row, float_row in zip(layer.weight.rows(), lin.weight.tolist(), strict=True):
            assert exact_row == tuple(exact_from_float(v) for v in float_row)
        assert lin.bias is not None
        assert layer.bias.column_values() == tuple(exact_from_float(v) for v in lin.bias.tolist())


@pytest.mark.parametrize("widths", WIDTHS)
@settings(max_examples=30, deadline=None)
@given(data=st.data())
def test_exact_forward_matches_reference_and_float(
    widths: tuple[int, ...], data: st.DataObject
) -> None:
    model = seeded_torch_mlp(widths, seed=7)
    net = ExactMLP.from_torch(model)
    x = data.draw(st.lists(rationals(), min_size=widths[0], max_size=widths[0]))

    exact = net(x)
    weights = [list(map(list, layer.weight.rows())) for layer in net.layers]
    biases = [list(layer.bias.column_values()) for layer in net.layers]
    assert list(exact) == mlp_forward(weights, biases, x)

    # float64 forward pass on the same parameters agrees up to rounding.
    with torch.no_grad():
        approx = model.double()(torch.tensor([[float(v) for v in x]], dtype=torch.float64))[0]
    for e, a in zip(exact, approx.tolist(), strict=True):
        assert float(e) == pytest.approx(a, rel=1e-9, abs=1e-9)


def test_activation_pattern_uses_strict_positivity() -> None:
    # One hidden neuron z = x - 1: inactive at x = 1 (z = 0), active just above.
    net = ExactMLP.from_float_parameters([[[1.0]], [[1.0]]], [[-1.0], [0.0]])
    assert net.activation_pattern([Fraction(1)]) == ((False,),)
    assert net.activation_pattern([Fraction(101, 100)]) == ((True,),)
    assert net([Fraction(3)]) == (Fraction(2),)


def test_structure_is_validated() -> None:
    with pytest.raises(ValueError, match="do not chain"):
        ExactMLP.from_float_parameters([[[1.0, 2.0]], [[1.0, 1.0]]], [[0.0], [0.0]])
    bad = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 1))
    with pytest.raises(ValueError, match="ReLU between"):
        ExactMLP.from_torch(bad)
    with pytest.raises(TypeError):
        ExactMLP.from_torch(torch.nn.Linear(2, 1))
