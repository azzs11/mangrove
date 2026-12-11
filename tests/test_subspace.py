from fractions import Fraction

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from _reference import rationals, seeded_torch_mlp
from mangrove.exact import QMatrix
from mangrove.network import ExactMLP
from mangrove.subspace import Neighbourhood, random_directions, restrict


def _affine(x0: list[Fraction], d: QMatrix, t: list[Fraction]) -> list[Fraction]:
    dt = (d @ QMatrix.column(t)).column_values()
    return [a + b for a, b in zip(x0, dt, strict=True)]


@settings(max_examples=40, deadline=None)
@given(data=st.data(), p=st.integers(1, 3))
def test_restriction_commutes_with_evaluation(data: st.DataObject, p: int) -> None:
    net = ExactMLP.from_torch(seeded_torch_mlp((5, 6, 4, 2), seed=3))
    x0 = data.draw(st.lists(rationals(), min_size=5, max_size=5))
    d = QMatrix(
        data.draw(st.lists(st.lists(rationals(), min_size=p, max_size=p), min_size=5, max_size=5))
    )
    t = data.draw(st.lists(rationals(), min_size=p, max_size=p))
    local = restrict(net, x0, d)
    x = _affine(x0, d, t)
    # Exact identities, not approximations: same outputs and same activation pattern.
    assert local(t) == net(x)
    assert local.activation_pattern(t) == net.activation_pattern(x)


@pytest.mark.parametrize(("n", "p"), [(2, 2), (10, 3), (784, 8)])
def test_random_directions_are_exact_and_orthonormal_to_float_precision(n: int, p: int) -> None:
    d = random_directions(n, p, seed=11)
    assert d.shape == (n, p)
    gram = d.transpose() @ d
    for i in range(p):
        for j in range(p):
            target = 1.0 if i == j else 0.0
            assert float(gram[i, j]) == pytest.approx(target, abs=1e-12)
    for row in d.rows():
        assert all(x.denominator & (x.denominator - 1) == 0 for x in row)


def test_random_directions_are_reproducible() -> None:
    assert random_directions(20, 4, seed=5) == random_directions(20, 4, seed=5)
    assert random_directions(20, 4, seed=5) != random_directions(20, 4, seed=6)


def test_neighbourhood_vertices_map_to_subspace_vertices() -> None:
    net = ExactMLP.from_torch(seeded_torch_mlp((6, 5, 1), seed=2))
    center = tuple(Fraction(k, 7) for k in range(6))
    nb = Neighbourhood(center, random_directions(6, 3, seed=1), Fraction(1, 200))
    local = nb.local_network(net)
    r = nb.radius
    subspace_vertices = []
    for p in range(nb.dim):
        for sign in (1, -1):
            subspace_vertices.append([sign * r if q == p else Fraction(0) for q in range(nb.dim)])
    for v_input, v_sub in zip(nb.vertices(), subspace_vertices, strict=True):
        assert net(list(v_input)) == local(v_sub)


def test_restrict_validates_dimensions() -> None:
    net = ExactMLP.from_torch(seeded_torch_mlp((3, 2, 1), seed=0))
    with pytest.raises(ValueError, match="rows"):
        restrict(net, [Fraction(0)] * 3, QMatrix([[1], [0]]))
    with pytest.raises(ValueError, match="radius"):
        Neighbourhood((Fraction(0),) * 3, QMatrix([[1], [0], [0]]), Fraction(0))
