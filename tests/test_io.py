import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from _reference import seeded_torch_mlp
from mangrove.io import NetworkDocument, Provenance, dumps, load, loads, render_json_schema, save
from mangrove.network import ExactMLP
from mangrove.subspace import random_directions, restrict

SCHEMA_PATH = Path(__file__).resolve().parents[1] / "schemas" / "network.v1.schema.json"


@pytest.mark.parametrize("widths", [(2, 3, 1), (4, 5, 5, 3)])
def test_round_trip_is_exact(widths: tuple[int, ...], tmp_path: Path) -> None:
    net = ExactMLP.from_torch(seeded_torch_mlp(widths, seed=1))
    prov = Provenance(source="torch", note="seeded test network")
    path = tmp_path / "net.json"
    save(path, net, prov)
    loaded, loaded_prov = load(path)
    assert loaded == net
    assert loaded_prov == prov


def test_non_dyadic_rationals_survive() -> None:
    # Restricted networks have non-dyadic entries in general; the format must carry any rational.
    net = ExactMLP.from_torch(seeded_torch_mlp((6, 4, 1), seed=2))
    local = restrict(net, [0, 1, 2, 3, 4, 5], random_directions(6, 2, seed=0).scale(3))
    text = dumps(local, Provenance(source="restriction"))
    assert loads(text)[0] == local


def test_rationals_are_strings_never_json_numbers() -> None:
    net = ExactMLP.from_float_parameters([[[0.1]], [[1.0]]], [[0.0], [0.0]])
    doc = json.loads(dumps(net, Provenance(source="test")))
    assert doc["layers"][0]["weight"][0][0] == "3602879701896397/36028797018963968"


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d["layers"][0]["bias"].__setitem__(0, 0.5),
        lambda d: d["layers"][0]["bias"].__setitem__(0, "1/0"),
        lambda d: d.__setitem__("version", 2),
        lambda d: d.__setitem__("extra", True),
    ],
)
def test_malformed_documents_are_rejected(mutate: object) -> None:
    net = ExactMLP.from_float_parameters([[[1.0]], [[1.0]]], [[0.0], [0.0]])
    doc = json.loads(dumps(net, Provenance(source="test")))
    assert callable(mutate)
    mutate(doc)
    with pytest.raises(ValidationError):
        NetworkDocument.model_validate(doc)


def test_committed_schema_matches_the_model() -> None:
    assert SCHEMA_PATH.read_text(encoding="utf-8") == render_json_schema(), (
        "schemas/network.v1.schema.json is stale; run `make schema`"
    )
